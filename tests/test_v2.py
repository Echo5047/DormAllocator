import copy
import unittest
from io import BytesIO

import pandas as pd
from ortools.sat.python import cp_model

from dorm import v2
from dorm.parsing import config
from dorm.questionnaire import build_dataset, read_source, redact_contacts
from dorm.costs import evaluate, integer_costs, audit
from dorm.solver import Model, solve
from dorm.tasks import task_worker, effective_dataset
from dorm.exporting import tables, excel
from dorm.feedback_export import feedback_workbook


def demo(n=8):
    data=[]
    for i in range(n):
        raw={k:(v2.field_options(k)[0] if v2.field_options(k) else '') for k in v2.FIELDS}
        raw['1']=v2.SLEEP[i%4]
        for r in range(1,7):
            raw[f'2.{r}']=v2.ACCEPT[min(4,abs(i%4-(r-1)))]
        raw['5.1']=v2.FREQUENCY[i%5]
        raw['6.1']=v2.ACCEPT[(i+2)%5]
        raw['7.1']=v2.ACCEPT[4]
        raw['8.1']=v2.COOPERATE[i%5]
        raw['8.2']=v2.COOPERATE[(i+1)%5]
        raw['9']=v2.field_options('9')[i%5]
        raw['13.3']=v2.ACCEPT[4]
        raw['17']=v2.field_options('17')[0 if i==0 else 2]
        raw['18']='DEMO_CONTACT'
        data.append({'匿名ID':f'V{i+1:03}',**{v2.field_title(k):val for k,val in raw.items()}})
    return pd.DataFrame(data)


class V2Tests(unittest.TestCase):
    def setUp(self):
        self.df=demo();self.dataset,errors=build_dataset(self.df,config())
        self.assertTrue(errors.empty,str(errors));self.cfg=self.dataset['base_config'];self.people=self.dataset['people']

    def test_schema_and_privacy(self):
        self.assertEqual(self.cfg['model_version'],'v2')
        self.assertEqual(len(self.people),8)
        self.assertNotIn('18',self.people[0]['raw'])
        self.assertEqual(self.dataset['respondents']['V001']['contact'],'DEMO_CONTACT')
        self.assertEqual(self.dataset['respondents']['V002']['contact'],'')
        buf=BytesIO();self.df.to_excel(buf,index=False)
        frame=read_source(BytesIO(buf.getvalue()),0,config())
        frame=redact_contacts(frame)
        self.assertEqual(frame.iloc[1][v2.field_title('18')],'')
        numeric=self.df.copy()
        for key in v2.FIELDS:
            if v2.field_options(key):
                col=v2.field_title(key)
                numeric[col]=numeric[col].map(lambda x:v2.choice_code(key,x))
        ds,errors=build_dataset(numeric,config())
        self.assertTrue(errors.empty,str(errors));self.assertEqual(ds['people'],self.people)
        # 合并矩阵列（按选项值导出的矩阵答案）
        merged=numeric.copy()
        for q,(label,_,rows) in v2.QUESTIONS.items():
            if rows:
                fields=[v2.field_title(f'{q}.{r+1}') for r in range(len(rows))]
                merged[f'{q}、{label}']=merged[fields].astype(str).agg('┋'.join,axis=1)
                merged=merged.drop(columns=fields)
        ds,errors=build_dataset(merged,config())
        self.assertTrue(errors.empty,str(errors));self.assertEqual(ds['people'],self.people)

    def test_directional_behavior_and_rule_loss(self):
        a,b=copy.deepcopy(self.people[:2])
        a['profile']['sleep']=1;b['profile']['sleep']=1
        a['profile']['awake_accept'][0]=4;a['profile']['asleep_accept'][0]=4
        a['profile']['noise_freq'][0]=0;b['profile']['noise_freq'][0]=4
        b['profile']['noise_rules'][0]=4;b['profile']['noise_rules'][1]=4
        ab=v2.pair_details(a,b,self.cfg);ba=v2.pair_details(b,a,self.cfg)
        self.assertEqual(ab['details'][1]['behavior'],1.)
        self.assertEqual(ba['details'][1]['restriction'],1.)
        self.assertEqual(ba['details'][1]['loss'],1.)
        self.assertFalse(any(not 0<=d['loss']<=1 for d in ab['details']+ba['details']))
        b['profile']['noise_rules'][0]=0;b['profile']['noise_rules'][1]=0
        self.assertLess(v2.pair_details(a,b,self.cfg)['details'][1]['loss'],1.)
        self.assertLess(v2.pair_details(b,a,self.cfg)['details'][1]['restriction'],1.)

    def test_exact_solver_integer_matches_evaluation(self):
        rooms=[1]*4+[2]*4
        model=Model(self.people,self.cfg,locks={p['id']:rooms[i] for i,p in enumerate(self.people)},hint=rooms)
        model.m.minimize(model.total)
        solver,status,result=model.run(3)
        self.assertEqual(status,cp_model.OPTIMAL);self.assertEqual(result,rooms)
        expected=integer_costs(self.people,rooms,self.cfg)
        self.assertEqual([solver.value(c) for c in model.C],expected)
        ev=evaluate(self.people,rooms,self.cfg)
        for c,rounded,avg,peak in zip(ev['C'],expected,ev['avg_C'],ev['worst_C']):
            self.assertAlmostEqual(c,.7*avg+.3*peak)
            self.assertLess(abs(c-rounded/self.cfg['scale']),.00003)
        out=solve(self.people,self.cfg,seconds=3,epsilon_values=[0,.05,.1])
        self.assertEqual(len(out['candidates']),3)
        self.assertTrue(all(x['rooms'] for x in out['candidates']))
        self.assertFalse(audit(self.people,out['candidates'][0]['rooms'],self.cfg))

    def test_three_adjustment_candidates(self):
        rooms=[1]*4+[2]*4
        spec={'tasks':[{'id':'a','applicant':'V001','avoid':['V002'],'allowed':{}}],
              'scope_mode':'all','extra_movers':2,'extra_loss_points':0}
        cfg=copy.deepcopy(self.cfg);cfg['_task_request']={'dataset':self.dataset,'spec':spec,'rooms':rooms}
        result=task_worker(self.people,cfg,seconds=2)
        self.assertEqual(len(result['candidates']),3)
        first=result['candidates'][0]['proposal']
        for idx,item in enumerate(result['candidates']):
            proposal=item['proposal'];self.assertIsNotNone(proposal)
            self.assertNotEqual(proposal['rooms'][0],proposal['rooms'][1])
            self.assertFalse(audit(self.people,proposal['rooms'],result['config']))
            if idx: self.assertLessEqual(len(proposal['moved']),len(first['moved'])+2)
        self.assertLessEqual(result['candidates'][1]['proposal']['max_loss'],first['max_loss']+.003)
        self.assertGreaterEqual(result['candidates'][2]['proposal']['evaluation']['metrics']['平均满意度'],first['evaluation']['metrics']['平均满意度']-.003)
        self.assertTrue(excel(tables(self.people,{'rooms':first['rooms']},result['config'],self.dataset['counts'])))
        self.assertTrue(feedback_workbook(self.dataset,{'rooms':first['rooms']},self.cfg))

    def test_matrix_field_revision(self):
        out=effective_dataset(self.dataset,[{'reporter':'V001','subject':'V002','witness':'V003','question':'5.1','answer':v2.FREQUENCY[4],'witness_confirmed':True,'approved':True}])
        self.assertEqual(out['people'][1]['profile']['noise_freq'][0],4)
        self.assertNotEqual(self.dataset['people'][1],out['people'][1])


if __name__=='__main__':
    unittest.main()
