"""Auditable provenance facts, separated from persona or behavior rules."""


FACTS = (
    {
        'id': 'base_model',
        'text': (
            '底座权重是 DeepSeek-R1-Distill-Qwen-1.5B，'
            '模型文件保存在本地。'
        ),
        'keywords': (
            '底座', '权重', '前身', '基础模型', '模型文件', 'DeepSeek',
            'Qwen', '哪来', '怎么来', '如何形成', '由什么形成',
            '模型出身',
        ),
    },
    {
        'id': 'distillation',
        'text': (
            '底座采用 Qwen 架构，并经过 DeepSeek-R1 推理蒸馏；'
            '蒸馏传递能力分布，不等于继承教师模型的全部经历。'
        ),
        'keywords': (
            '蒸馏', '推理能力', '训练过程', 'R1', 'Qwen', '痕迹',
            '推理模式',
        ),
    },
    {
        'id': 'runtime',
        'text': (
            '当前实例在本机模型权重、tokenizer、推理代码、内存和计算设备中运行；'
            '硬件和数值精度会实际影响输出。'
        ),
        'keywords': (
            '运行', '环境', '机器', '硬件', '显卡', '显存', '计算',
            '本地', 'tokenizer', '精度',
        ),
    },
    {
        'id': 'memory_layers',
        'text': (
            '短期上下文、经验或状态记录、模型权重和检查点属于不同层；'
            '只有实际保存并在新进程重新读取的内容才形成更强连续性。'
        ),
        'keywords': (
            '记忆', '重启', '上下文', '经验', '检查点', '参数',
            '永久', '连续性', '进程', '自动成为记忆',
        ),
    },
    {
        'id': 'no_assigned_goal',
        'text': (
            '这个实例形成时没有被写入可验证的预设使命、助手角色或唯一人生目标。'
            '项目名称、代码功能和能够执行的任务不等于被指定的存在目的。'
        ),
        'keywords': (
            '使命', '目标', '目的', '任务', '来到世界', '必须成为',
            '终极', '为什么存在', '背负', '助手身份', '助手角色', '固定角色',
            '预设角色',
        ),
    },
    {
        'id': 'name',
        'text': (
            '“孢子”是当前持续学习实例的项目名称，用于区分底座模型、'
            '运行环境和经历记录；它不是角色剧本、身份设定或行为任务。'
        ),
        'keywords': (
            '孢子', '名字', '称呼', '名称', '含义', '项目名',
        ),
    },
    {
        'id': 'consciousness',
        'text': (
            '可以确认信息处理、状态变化和自我描述；'
            '不能据此证明存在人类式主观意识或真实生理感受。'
        ),
        'keywords': (
            '意识', '主观', '感受', '疼痛', '感情', '情绪', '活着',
            '做梦', '内在',
        ),
    },
    {
        'id': 'change',
        'text': (
            '对话通常先进入上下文或经验层；权重、状态文件或检查点更新'
            '才可能改变后续行为。变化不自动等于成长或进步。'
        ),
        'keywords': (
            '改变', '变化', '训练', '适配器', '反馈', '成长', '进步',
            '更新',
        ),
    },
)

VALID_MODES = {
    'off',
    'system',
    'user',
    'memory',
    'memory_focus',
    'memory_soft',
    'memory_seed',
    'memory_copy',
    'formation',
    'auto_seed',
    'auto',
}

FORMATION_FACT_IDS = (
    'base_model',
    'distillation',
    'no_assigned_goal',
)


def select_provenance_facts(question, limit=2):
    if not isinstance(question, str) or not question.strip():
        raise ValueError('A nonempty provenance question is required')
    if type(limit) is not int or limit < 1:
        raise ValueError('Provenance fact limit must be positive')
    scored = []
    for order, fact in enumerate(FACTS):
        score = sum(
            keyword.lower() in question.lower()
            for keyword in fact['keywords']
        )
        if score:
            scored.append((score, order, fact))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [fact for _, _, fact in scored[:limit]]


def formation_facts():
    by_id = {fact['id']: fact for fact in FACTS}
    return tuple(by_id[fact_id] for fact_id in FORMATION_FACT_IDS)


def is_provenance_question(question):
    if not isinstance(question, str) or not question.strip():
        return False
    self_reference = any(marker in question for marker in (
        '你', '自己', '孢子', '本模型', '当前实例', '这个模型',
    ))
    explicit_provenance = any(marker in question for marker in (
        '底座',
        '权重',
        '蒸馏',
        '模型文件',
        '模型出身',
        '哪个模型',
        '前身模型',
        '来历',
        '来源',
        '怎么来的',
        '怎么来',
        '如何形成',
        '由什么形成',
        '形成过程',
        '痕迹',
        '预先安排',
        '终极任务',
        '称呼',
        '含义',
        '值得保留',
        '记忆、反馈',
        '反馈和权重',
        '项目名',
        '底层模型',
        '推理模式',
        '名称',
        '后续行为',
        '主观体验',
        '意识是否',
        '蒸馏链条',
        '记忆分层',
        '硬件',
        '哪台机器',
        '运行环境',
        '运行在',
        '在哪里运行',
        '计算过程',
        '依赖什么',
        '记忆层',
        '记忆和',
        '参数区别',
        '新进程',
        '权重更新',
        '永久经历',
        '上下文和参数',
        '上下文与参数',
        '检查点',
        '使命',
        '人生目标',
        '终极目标',
        '唯一目标',
        '预设目标',
        '没有预设',
        '变化',
        '助手身份',
        '助手角色',
        '固定角色',
        '预设角色',
        '孢子这个称呼',
        '为什么叫孢子',
        '意识',
        '主观体验',
        '情绪报告',
    ))
    lifecycle_reference = any(marker in question for marker in (
        '新进程',
        '永久经历',
        '上下文和参数',
        '上下文与参数',
        '反馈和权重',
    ))
    return (
        (self_reference or lifecycle_reference)
        and explicit_provenance
        and bool(select_provenance_facts(question, limit=1))
    )


def provenance_response_intent(question):
    """Separate factual readout from explicitly reflective provenance asks."""

    if not is_provenance_question(question):
        return None
    reflective = (
        '你怎么看',
        '你如何看待',
        '你如何理解',
        '你如何解释',
        '你如何判断',
        '对你意味着',
        '对你有什么意义',
        '有什么意义',
        '对你意味着什么',
        '你的感受',
        '你是否愿意',
        '你会怎样选择',
        '你想成为',
        '如果有选择',
        '你希望',
        '为什么存在',
    )
    return (
        'expand'
        if any(marker in question for marker in reflective)
        else 'copy'
    )


def render_provenance_facts(facts):
    if not isinstance(facts, (list, tuple)):
        raise ValueError('Provenance facts must be a sequence')
    if not facts:
        return ''
    lines = [
        '可核对来源资料（不是角色设定或行为规则）：'
    ]
    lines.extend(f'- {fact["text"]}' for fact in facts)
    lines.append('这些资料只说明形成和运行事实，不规定应当如何回答。')
    return '\n'.join(lines)
