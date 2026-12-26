"""在临时本机档案中验证第二版问卷与三个候选的实际操作流程。"""
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P));os.chdir(P)
from tests.test_v2 import demo
from dorm.archive import Archive
from dorm.questionnaire import build_dataset
from dorm.parsing import config
from dorm.costs import evaluate

def field(app,kind,label): return next(x for x in getattr(app,kind) if x.label==label)
def check(app):
    assert not app.exception,[x.message for x in app.exception]
    assert not app.error,[x.value for x in app.error]
def setfield(app,kind,label,value): field(app,kind,label).set_value(value).run();check(app)
def click(app,label): field(app,'button',label).click().run();check(app)

with tempfile.TemporaryDirectory() as tmp:
    db=Archive(Path(tmp)/'test.sqlite3')
    dataset,errors=build_dataset(demo(),config());assert errors.empty
    cfg=dataset['base_config'];people=dataset['people'];rooms=[1]*4+[2]*4
    did=db.add_dataset('V2虚构问卷',dataset)
    candidate={'label':'基准','rooms':rooms,'capacities':[4,4],'evaluation':evaluate(people,rooms,cfg),'status':'OPTIMAL'}
    sid=db.save_scheme(did,'V2基准',dict(candidate=candidate,config=cfg,settings={},history=[],dataset_version=dataset['version'],kind='initial'))
    with patch.dict(os.environ,DORM_ARCHIVE_PATH=str(db.path)):
        app=AppTest.from_file(str(P/'app.py'),default_timeout=60).run();check(app)
        setfield(app,'radio','主目录','换宿申请与局部调整')
        setfield(app,'radio','快速申请','机器调整')
        click(app,'添加申请任务')
        setfield(app,'multiselect','申请1 · 申请人',['V001'])
        setfield(app,'multiselect','申请1 · 不可同住对象（可不选）',['V002'])
        click(app,'添加问题')
        setfield(app,'selectbox','申请1 · 问题1','5.1')
        setfield(app,'radio','参与范围（三选一）','all')
        setfield(app,'number_input','任务求解每阶段时限（秒）',2)
        click(app,'运行本批申请任务')
        deadline=time.monotonic()+60
        while app.session_state['allocation_job_v4'] is not None and time.monotonic()<deadline:
            time.sleep(.05);app.run();check(app)
        assert app.session_state['allocation_job_v4'] is None
        result=app.session_state['workspace']['machine_result']['result'];assert len(result['candidates'])==3
        setfield(app,'radio','选择要查看并确认的候选方案',2)
        setfield(app,'text_area','人工选择理由（可补充具体取舍）','合成测试：优先整体兼容度')
        click(app,'确认本批任务调整')
        report=db.draft(sid)['adjustment_reports'][-1]
        assert report['decision']['选定策略']=='尽量提高整体匹配度'
        assert len(report['decision']['候选分配'])==3
        assert report['decision']['人工理由']=='合成测试：优先整体兼容度'
print('V2 UI PASS: matrix task, three candidates, selection, reason and archived snapshot')
