"""已发布的问卷v2（2026-12-17）解析及方向性行为/规则冲突。

只使用问卷实际询问的变量；没有实际行为题的情境仅标记为待核实的
规则风险，不伪造行为。Q16自由文本由管理员核实，不自动变成硬约束。
"""
import copy, hashlib, json, re
import pandas as pd
from .parsing import norm

ACCEPT = ["比较满意","可接受，不需要特别协商","勉强接受，需要事先协商","暂时可忍受，但长期如此我会希望调整","不能接受"]
COOPERATE = ["愿意遵守","基本愿意，偶尔有特殊情况会提前说明","只愿意在室友明确表示准备睡觉后遵守","可以协商，但不能保证每次遵守","不愿意接受"]
ADJUST = ["愿意","基本愿意","视情况而定","不愿意"]
FREQUENCY = ["从不","偶尔，每周不超过1次","有时，每周2—3次","经常，每周4次以上","几乎每天"]
IMPORTANCE = ["几乎无影响","有轻微影响","需要协商","明显影响住宿体验","会使我申请调整"]
ACCEPT_LOSS = [0.0, .2, .5, .7, 1.0]
FREQ = [0.0, .25, .5, .75, 1.0]
SLEEP = ["23:00以前","23:00—24:00","0:00—1:00","1:00—2:00","2:00以后","没有比较固定的入睡时间"]
QUESTIONS = {
  1: ("在没有考试、赶作业等特殊情况时，你通常几点准备入睡？", SLEEP, []),
  2: ("你对以下不同入睡时间的室友分别有多大接受程度？", ACCEPT, SLEEP[:5]+["没有固定入睡时间"]),
  3: ("如果室友的入睡时间与你不同，你愿意对自己的作息进行哪些调整？", ADJUST, ["将自己的入睡时间提前30分钟以内","将自己的入睡时间推迟30分钟以内","将自己的入睡时间调整1小时左右","不改变入睡时间，但在室友睡后减少活动","不改变入睡时间，但接受使用床帘、耳塞等方式减少相互影响"]),
  4: ("如果室友比你早睡，你能否接受室友提出以下要求？", COOPERATE, ["室友准备睡觉后关闭宿舍主灯，改用台灯","室友准备睡觉后电话或语音到宿舍外进行","室友准备睡觉后停止较长时间的聊天","室友准备睡觉后减少键盘、整理物品等声音","室友准备睡觉后使用耳机，不播放外放声音"]),
  5: ("你本人通常会进行以下行为吗？", FREQUENCY, ["23:00后在宿舍进行短时间电话或语音","23:00后进行超过10分钟的电话或语音","23:00后与室友聊天","23:00后进行游戏语音","23:00后使用外放声音","室友准备睡觉后继续使用键盘或整理物品"]),
  6: ("在“23:00以后，但你尚未准备睡觉”时，你对室友以下行为的接受程度如何？", ACCEPT, ["偶尔进行5分钟以内的低声电话或语音","进行超过10分钟的电话或语音","与其他室友低声聊天","进行游戏语音","使用手机、电脑或音箱外放声音","持续使用键盘或进行其他有规律的声音活动"]),
  7: ("在“你已经明确表示准备睡觉或已经入睡”后，你对室友以下行为的接受程度如何？", ACCEPT, ["短时间低声电话或语音","超过10分钟的电话或语音","与其他室友聊天","游戏语音","使用外放声音","持续使用键盘或整理物品","打开宿舍主灯"]),
  8: ("如果室友对安静程度有要求，你愿意接受以下哪些限制？", COOPERATE, ["23:00以后所有电话都到宿舍外进行","只有在室友准备睡觉后，电话才到宿舍外进行","室友准备睡觉后停止游戏语音","室友准备睡觉后不再进行长时间聊天","23:00以后所有电子设备都使用耳机","室友准备睡觉后关闭主灯","室友准备睡觉后尽量减少键盘和整理物品的声音"]),
  9: ("你通常多久处理外卖包装和有气味的食物垃圾？", ["使用后立即处理","当天处理","第二天处理","通常保留2—3天","没有固定处理时间"], []),
 10: ("你通常多久处理普通生活垃圾？", ["每天处理","垃圾桶装满后处理","每2—3天处理","每周处理一次","通常由室友提醒后处理"], []),
 11: ("你通常如何参与宿舍公共区域清洁？", ["会主动清洁，不需要固定安排","愿意按照固定值日表完成","室友提出时会参与","只愿意清洁自己使用的区域","一般不参与公共区域清洁"], []),
 12: ("你的个人物品会占用公共区域吗？", ["基本不会","偶尔短时间占用","会占用少量固定空间","经常占用较多公共空间","没有特别注意这一问题"], []),
 13: ("你对室友以下卫生行为的接受程度如何？", ACCEPT, ["外卖包装和食物垃圾当天处理","外卖包装和食物垃圾第二天处理","有气味的垃圾保留2天以上","普通生活垃圾装满后再处理","只清洁个人区域，不参与公共区域清洁","需要提醒后才参与值日","个人物品长期占用部分公共区域","在宿舍使用香水、香薰等有明显气味的物品"]),
 14: ("如果室友提出以下卫生要求，你愿意接受吗？", COOPERATE, ["有气味的食物垃圾必须当天处理","普通垃圾装满后必须及时处理","按固定值日表清洁公共区域","个人物品不能长期放在公共区域","使用卫生间、洗手池后需要简单清理","宿舍内不得使用香水、香薰等明显气味物品","每周安排一次集体清洁"]),
 15: ("以下三方面与你不匹配时，对你的实际影响有多大？", IMPORTANCE, ["入睡时间不同","夜间声音习惯不同","卫生习惯不同"]),
 16: ("关于宿舍生活习惯或室友相处，你还有什么想补充说明的？", [], []),
 17: ("你是否愿意参加后续模拟宿舍分配反馈？", ["愿意参加后续两轮反馈","可以联系我，视具体时间决定","不愿意参加后续反馈"], []),
 18: ("如果愿意参与后续反馈，请留下你的联系方式。", [], []),
}
FIELDS = {f"{q}.{r+1}" if rows else str(q): (q,r if rows else None)
          for q,(_,_,rows) in QUESTIONS.items() for r in range(len(rows) or 1)}
BEHAVIOR_FIELDS = ("1", *tuple(f"5.{r}" for r in range(1,7)), "9","10","11","12")

def field_title(key):
    q,r=FIELDS[str(key)]; name,_,rows=QUESTIONS[q]
    return f"{q}、{name}"+(f"—{rows[r]}" if r is not None else "")

def field_options(key):
    return QUESTIONS[FIELDS[str(key)][0]][1]

def v2_config(base):
    cfg=copy.deepcopy(base)
    cfg.update(model_version="v2", version="v2.1", worst_weight=.3, mitigation=.5,
               headers={k:field_title(k) for k in FIELDS},
               options={k:{v:i+1 for i,v in enumerate(field_options(k))} for k in FIELDS if field_options(k)})
    return cfg

def is_v2(cfg):
    return cfg.get("model_version")=="v2"

def detect_v2(names):
    names=[norm(n) for n in names]
    # v1 Q3与v2 Q1题干相同；不能仅靠题干判断版本。
    return any((_prefix(n,1) and norm(QUESTIONS[1][0]) in n) or
               norm(QUESTIONS[2][0]) in n or norm(QUESTIONS[15][0]) in n for n in names) or (
               any(_prefix(n,17) for n in names) and any(_prefix(n,2) for n in names))

def _prefix(name,q):
    return bool(re.match(rf"^(?:Q)?{q}(?:[、.：:）)_\-]|$)",norm(name),re.I))

def discover_columns(names):
    """支持问卷星按文本/按选项值导出，矩阵分列或每题合并列。
    不按列序猜测未知矩阵子项，避免把不同情境误配。"""
    cols={}
    for q,(title,opts,rows) in QUESTIONS.items():
        group=[n for n in names if _prefix(n,q) or norm(title) in norm(n)]
        if not rows:
            matches=[n for n in group if norm(title) in norm(n)]
            if not matches: matches=group
            if len(matches)==1: cols[str(q)]=matches[0]
            elif q in (16,18) and not matches: continue
            else: raise ValueError(f"v2 Q{q}列缺失或重复")
            continue
        mapping={}
        for r,row in enumerate(rows,1):
            key=f"{q}.{r}"
            candidate=[n for n in group if norm(row) in norm(n)]
            if not candidate:
                candidate=[n for n in group if re.match(rf"^(?:Q)?{q}[._-]{r}(?:\D|$)",norm(n),re.I)]
            if len(candidate)==1: mapping[key]=candidate[0]
            elif len(candidate)>1: raise ValueError(f"v2 Q{key}矩阵子题重复")
        if len(mapping)==len(rows) and len(set(mapping.values()))==len(rows): cols.update(mapping)
        elif not mapping and len(group)==1:
            cols.update({f"{q}.{r}":group[0] for r in range(1,len(rows)+1)})
        else: raise ValueError(f"v2 Q{q}矩阵列无法完整对应，请使用包含子题名称的问卷星导出表")
    return cols

def choice_code(key,value):
    opts=field_options(key); text=norm(value)
    if re.fullmatch(r"\d+(?:\.0+)?",text):
        k=int(float(text))
        if 1<=k<=len(opts): return k
    for k,opt in enumerate(opts,1):
        if text==norm(opt) or text==norm(f"{k}、{opt}"): return k
    raise ValueError(f"Q{key}未识别答案：{value}")

def extract_answers(row,cols):
    result={}
    for key,(q,r) in FIELDS.items():
        if key not in cols:
            result[key]="";continue
        val=str(row[cols[key]]).strip()
        if r is not None and sum(c==cols[key] for c in cols.values())>1:
            parts=[s.strip() for s in re.split(r"[┋|；;\n]+",val)]
            if len(parts)!=len(QUESTIONS[q][2]): raise ValueError(f"Q{q}矩阵合并列的答案数量错误")
            val=parts[r]
        if field_options(key): result[key]=field_options(key)[choice_code(key,val)-1]
        else: result[key]=val
    return result

def person_from_raw(sid,line,raw):
    """raw仅包含Q1-Q16，联系方式永不进入求解对象。"""
    values={key:choice_code(key,raw[key])-1 for key in FIELDS
            if FIELDS[key][0]<=15 and field_options(key)}
    arr=lambda q:[values[f"{q}.{i+1}"] for i in range(len(QUESTIONS[q][2]))]
    weights=[x+1 for x in arr(15)]
    return dict(id=sid,line=line,raw={k:v for k,v in raw.items() if FIELDS[k][0]<=16},
                model_version="v2",weights=weights,priority={"sleep":1.,"noise":1.,"clean":1.},
                alpha=[w/sum(weights) for w in weights],
                profile={"sleep":values["1"],"sleep_accept":arr(2),"sleep_adjust":arr(3),
                         "early_rules":arr(4),"noise_freq":arr(5),"awake_accept":arr(6),
                         "asleep_accept":arr(7),"noise_rules":arr(8),
                         "hygiene":[values[str(q)] for q in range(9,13)],
                         "hygiene_accept":arr(13),"hygiene_rules":arr(14)},
                requirements=[{"text":raw["16"],"kind":"manual"}] if raw.get("16") else [])

def build_dataset(df,cfg,source_label="",sheet=""):
    cols=discover_columns(df.columns);people=[];errors=[];respondents={};frame=[];ids=set();serials=set();blank=0;warnings=[];seen={}
    for index,(_,row) in enumerate(df.iterrows(),2):
        if all(not str(v).strip() for v in row): blank+=1;continue
        try:
            sid=str(row.get("匿名ID","")).strip() or f"S{index-1:04d}"
            serial=str(row.get("序号","")).strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}",sid) or sid in ids: raise ValueError("匿名ID格式无效或重复")
            if serial and serial in serials: raise ValueError("原始序号重复")
            raw=extract_answers(row,cols)
            consent=raw["17"] in QUESTIONS[17][1][:2]
            raw["18"]=raw["18"] if consent else ""
            p=person_from_raw(sid,index,raw)
            sig=tuple(p["raw"].values())
            if sig in seen: warnings.append({"Excel行":index,"问题":f"与行{seen[sig]}回答相同，请人工核查"})
            seen[sig]=index;ids.add(sid)
            if serial: serials.add(serial)
            people.append(p);respondents[sid]={"answers":raw,"can_contact":consent,"contact":raw["18"]}
            frame.append({"匿名ID":sid,**{field_title(k):v for k,v in raw.items()}})
        except (ValueError,KeyError,TypeError) as exc: errors.append({"Excel行":index,"问题":str(exc)})
    if errors: return None,pd.DataFrame(errors)
    counts=dict(total=len(df),valid=len(people),invalid=0,blank=blank,warnings=warnings,notes=[
        {"处理":"问卷v2没有单独硬约束题；不能接受记为高损失，需要人工核实，不自动判定不可同住。"}])
    dataset=dict(people=people,respondents=respondents,frame=frame,columns=list(frame[0]) if frame else [],
                 counts=counts,source_label=source_label,sheet=sheet,base_config=cfg)
    dataset["version"]=hashlib.sha256(json.dumps({"frame":frame,"config":cfg},ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    return dataset,pd.DataFrame()

def cooperate(code,context):
    # 选项3的条件必须与规则触发情境一致；卫生题沿用了夜间选项，
    # 其意义不确定，按0.5的暂定系数并提示人工核实。
    return [1.,.8,.5 if context!="awake" else 0.,.2,0.][code]

def sleep_help(person,other):
    p=person["profile"]; diff=p["sleep"]-other["profile"]["sleep"]
    c=[1.,.8,.5,0.]
    if p["sleep"]==5 or other["profile"]["sleep"]==5 or diff==0: time=0.
    else:
        time=max(.5*c[p["sleep_adjust"][0 if diff>0 else 1]],c[p["sleep_adjust"][2]])/max(1,abs(diff))
    return max(time,.5*c[p["sleep_adjust"][3]],.4*c[p["sleep_adjust"][4]])

def _noise_c(person,other,r,context):
    p=person["profile"]; row=({0:0,1:0,4:4} if context=="awake" else {0:1,1:1,2:3,3:2,4:4,5:6,6:5}).get(r)
    if row is None: return 0.,False
    val=cooperate(p["noise_rules"][row],context)
    # Q4专门询问早睡室友的规则，适用时采用两项回答中较保守的一项。
    q4={0:1,1:1,2:2,4:4,5:3,6:0}.get(r)
    if context=="asleep" and q4 is not None and p["sleep"]<5 and other["profile"]["sleep"]<p["sleep"]:
        val=min(val,cooperate(p["early_rules"][q4],context))
    return val,True

def pair_details(a,b,cfg):
    """计算a受到b的方向性损失；返回分维度均值、最严重项和可解释明细。"""
    i,j=a["profile"],b["profile"]; factor=cfg.get("mitigation",.5); details=[]
    def append(dim,label,raw_a,mitigation,burden,review=False,counted=True):
        residual=raw_a*(1-factor*mitigation)
        loss=1-(1-residual)*(1-burden)
        details.append(dict(dimension=dim,scenario=label,behavior=raw_a,cooperate=mitigation,
                            residual=residual,restriction=burden,loss=loss,counted=counted,review=review or raw_a>=.99 or burden>=.99))
    ai=ACCEPT_LOSS[i["sleep_accept"][j["sleep"]]]
    aj=ACCEPT_LOSS[j["sleep_accept"][i["sleep"]]]
    append("sleep","入睡时间差异",ai,sleep_help(b,a) if ai>=.5 else 0.,
           1-sleep_help(a,b) if aj>=.5 and i["sleep"]!=j["sleep"] else 0.)
    for r in range(7):
        # Q5第6项只观测睡后键盘；第7项主灯没有实际行为题，不虚构频率。
        contexts_i=["asleep"] if r>=5 or i["sleep"]==0 else ["awake","asleep"]
        contexts_j=["asleep"] if r>=5 or j["sleep"]==0 else ["awake","asleep"]
        candidates=[];restrictions=[]
        for context in contexts_i:
            idx=min(r,5)
            acc_i=ACCEPT_LOSS[(i["awake_accept"] if context=="awake" else i["asleep_accept"])[r]]
            freq_j=FREQ[j["noise_freq"][idx]] if r<6 else 0.
            cj,applicable_j=_noise_c(b,a,r,context)
            # 没有精确夜间时间分布，分别计算两个情境并取风险最高者，
            # 不把同一行为在两个时段重复累加。
            raw=acc_i*freq_j
            mit=cj if acc_i>=.5 and applicable_j else 0.
            candidates.append((raw*(1-factor*mit),raw,mit,context,acc_i>=.99 and freq_j>0))
        for context in contexts_j:
            acc_j=ACCEPT_LOSS[(j["awake_accept"] if context=="awake" else j["asleep_accept"])[r]]
            freq_i=FREQ[i["noise_freq"][min(r,5)]] if r<6 else 0.
            ci,applicable_i=_noise_c(a,b,r,context)
            burden=1-ci if acc_j>=.5 and applicable_i and freq_i>0 else 0.
            restrictions.append((burden,context,r==6 and acc_j>=.5 and applicable_i and ci<1))
        _,raw,mit,context,review=max(candidates,key=lambda x:x[0])
        burden,rule_context,rule_review=max(restrictions,key=lambda x:x[0])
        label=("23点后尚未睡觉：" if context=="awake" else "准备睡觉后：")+QUESTIONS[6 if context=="awake" else 7][2][r]
        if r==6: label+="（实际开灯行为未询问）"
        if burden: label+="；限制本人："+("23点后" if rule_context=="awake" else "室友准备睡后")
        append("noise",label,raw,mit,burden,review or rule_review or (r==5 and i["awake_accept"][5]>=2),r<6)
    # 卫生行为：仅使用实际题和最接近的接受题；没有对应实际题的香味、
    # 洗手池等保留规则风险，不假设该室友实际有这些行为。
    def hygiene_case(p,r):
        v=p["hygiene"][r]
        if r==0: return (0 if v<=1 else 1 if v==2 else 2), v>=2, v==4
        if r==1: return (None if v==0 else 3), v>=2, v>=2
        if r==2: return (None if v<=1 else 5 if v==2 else 4), v>=2, v==4
        return (None if v<=1 else 6),v>=2,v>=3
    for r,label in enumerate(["食物垃圾处理","普通垃圾处理","公共区域清洁","个人物品占用公共区域"]):
        x,need_j,uncertain_j=hygiene_case(j,r); y,need_i,uncertain_i=hygiene_case(i,r)
        ai=0. if x is None else ACCEPT_LOSS[i["hygiene_accept"][x]]
        aj=0. if y is None else ACCEPT_LOSS[j["hygiene_accept"][y]]
        cj=cooperate(j["hygiene_rules"][r],"hygiene");ci=cooperate(i["hygiene_rules"][r],"hygiene")
        append("clean",label,ai,cj if ai>=.5 and need_j else 0.,1-ci if aj>=.5 and need_i else 0.,
               uncertain_j or uncertain_i or i["hygiene_rules"][r]==2 or j["hygiene_rules"][r]==2)
    # Q13香味接受与Q14禁香味配合可以识别潜在规则冲突，但没有实际使用频率。
    potential=j["hygiene_accept"][7]>=2 and cooperate(i["hygiene_rules"][5],"hygiene")<1
    # 无实际使用题，不能把可能性当成已发生的行为或限制损失。
    append("clean","禁香水/香薰规则（实际使用需核实）",0.,0.,0.,potential,False)
    append("clean","洗手池清理、每周集体清洁（实际行为未询问）",0.,0.,0.,any(i["hygiene_rules"][r]>1 for r in (4,6)),False)
    dimension={d:sum(x["loss"] for x in details if x["dimension"]==d and x["counted"])/sum(x["dimension"]==d and x["counted"] for x in details) for d in ("sleep","noise","clean")}
    average=sum(w*dimension[d] for w,d in zip(a["alpha"],("sleep","noise","clean")))
    return dict(mean=average,worst=max(x["loss"] for x in details),dimensions=dimension,details=details)
