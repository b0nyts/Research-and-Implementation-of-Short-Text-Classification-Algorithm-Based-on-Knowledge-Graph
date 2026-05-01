# -*- coding: utf-8 -*-
import os
import pandas as pd
import jieba
import warnings
import re
from collections import defaultdict, Counter

warnings.filterwarnings("ignore")
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# ===================== 配置项（可根据自己的路径修改）=====================
CSV_OUTPUT_PATH = "C:/Users/86151/Desktop/KG_ShortText_Classify - fix/data/processed/train_final.csv"  # 你的训练集路径
KG_ENTITY_PATH = "C:/Users/86151/Desktop/KG_ShortText_Classify - fix/kg/triples/kg_entities.csv"  # 筛选后的实体保存路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MIN_WORD_FREQ = 10  # 最小词频阈值
CORR_THRESHOLD = 0.9   # 标签相关性阈值（≥80%才保留）
# 32类核心标签列表（包含你需要的drama/tv）
LABEL_LIST = [
    "health", "movie", "travel", "sports", "baby", "star", "news",
    "constellation", "game", "digi", "car", "food", "house", "it",
    "joke", "beauty", "money", "education", "pet", "music", "dress",
    "science", "lottery", "cultural", "comic", "manage", "design",
    "sex", "mass_communication", "photo", "drama", "tv", "unknown"
]
# 手动白名单（仅补漏，不用写全）
MANUAL_WHITELIST = {
    "health": {"病例", "治疗", "体检", "病毒", "感染", "疫苗", "预防", "方法", "健康", "累计", "筛查", "用药", "康复"},
    "movie": {"电影", "导演", "票房", "剧情", "演员", "新片", "院线", "翻拍", "助阵", "上映", "影评"},
    "travel": {"旅游", "酒店", "机票", "景点", "攻略", "民宿", "自驾", "签证", "打卡", "景区"},
    "sports": {"足球", "篮球", "奥运", "赛事", "运动员", "比赛", "夺冠", "训练", "裁判", "联赛"},
    "baby": {"奶粉", "早教", "辅食", "育儿", "纸尿裤", "奶瓶", "哄睡", "辅食", "疫苗", "早教"},
    "star": {"明星", "综艺", "演唱会", "红毯", "官宣", "绯闻", "专辑", "粉丝", "红毯", "直播"},
    "news": {"新闻", "时政", "热点", "民生", "政策", "事件", "报道", "评论", "辟谣"},
    "constellation": {"星座", "运势", "塔罗", "占卜", "配对", "星座", "生肖", "星盘"},
    "game": {"游戏", "手游", "端游", "攻略", "皮肤", "充值", "组队", "副本", "升级"},
    "digi": {"手机", "电脑", "数码", "平板", "耳机", "相机", "充电", "续航", "像素"},
    "car": {"汽车", "试驾", "油耗", "保养", "车险", "购车", "年检", "导航"},
    "food": {"美食", "菜谱", "食材", "探店", "烹饪", "外卖", "甜点", "火锅"},
    "house": {"地产", "房产", "装修", "房贷", "租房", "买房", "户型", "物业费"},
    "it": {"编程", "算法", "服务器", "互联网", "代码", "调试", "框架", "数据库"},
    "joke": {"搞笑", "幽默", "段子", "爆笑", "搞怪", "沙雕", "吐槽", "恶搞"},
    "beauty": {"美妆", "护肤", "口红", "面膜", "粉底液", "眼影", "卸妆", "防晒"},
    "money": {"理财", "股票", "基金", "存款", "收益", "风险", "定投", "分红"},
    "education": {"考试", "考研", "补课", "高考", "升学", "刷题", "择校", "录取"},
    "pet": {"宠物", "猫咪", "狗狗", "喂养", "驱虫", "疫苗", "洗澡", "训练"},
    "music": {"音乐", "歌曲", "专辑", "歌手", "作词", "作曲", "编曲", "演唱会"},
    "dress": {"时装", "穿搭", "服装", "配饰", "卫衣", "牛仔裤", "包包", "鞋子"},
    "science": {"科学家", "实验", "研究", "发现", "论文", "专利", "实验室", "数据"},
    "lottery": {"彩票", "开奖", "中奖", "号码", "奖池", "投注", "兑奖"},
    "cultural": {"文化", "非遗", "传统", "节日", "习俗", "礼仪", "文物", "古迹"},
    "comic": {"动漫", "漫画", "番剧", "声优", "cos", "漫展", "剧情", "角色"},
    "manage": {"管理", "职场", "团队", "效率", "面试", "薪资", "晋升", "考勤"},
    "design": {"设计", "创意", "美学", "排版", "UI", "配色", "原型", "交互"},
    "sex": {"两性", "情感", "婚恋", "相处", "表白", "约会", "分手", "复合"},
    "mass_communication": {"传媒", "媒体", "广告", "营销", "舆情", "公关", "品牌", "推广"},
    "photo": {"相机", "拍照", "摄影", "滤镜", "像素", "修图"},
    "drama": {"剧集", "戏剧", "剧本", "主演", "首播", "集数", "网剧", "翻拍"},
    # 新增tv标签核心实体
    "tv": {"电视", "卫视", "综艺", "收视率", "首播", "频道", "投屏"}
}
# 每类标签的种子词（用于共现扩实体）
# 每类标签的种子词（用于共现扩实体，1-2个/类，精准且无歧义）
SEED_WORDS = {
    # 基础生活/健康类
    "health": ["病例", "治疗"],  # 健康医疗核心
    "food": ["美食", "菜谱"],  # 饮食核心
    "travel": ["旅游", "景点"],  # 出行核心
    "house": ["房产", "装修"],  # 家居核心
    "car": ["汽车", "试驾"],  # 汽车核心
    "baby": ["奶粉", "早教"],  # 母婴核心
    "pet": ["宠物", "喂养"],  # 宠物核心

    # 娱乐/文化类
    "movie": ["电影", "票房"],  # 电影核心
    "tv": ["电视", "卫视"],  # 电视核心
    "drama": ["剧集", "戏剧"],  # 剧集/戏剧核心
    "music": ["音乐", "歌曲"],  # 音乐核心
    "game": ["游戏", "手游"],  # 游戏核心
    "comic": ["动漫", "漫画"],  # 动漫核心
    "star": ["明星", "综艺"],  # 明星/综艺核心
    "joke": ["搞笑", "段子"],  # 搞笑核心
    "cultural": ["文化", "非遗"],  # 文化核心
    "constellation": ["星座", "运势"],  # 星座核心

    # 消费/理财类
    "money": ["理财", "股票"],  # 理财核心
    "lottery": ["彩票", "开奖"],  # 彩票核心
    "dress": ["穿搭", "时装"],  # 穿搭核心
    "beauty": ["美妆", "护肤"],  # 美妆核心
    "digi": ["数码", "手机"],  # 数码核心
    "photo": ["摄影", "相机"],  # 摄影核心

    # 学习/职场类
    "education": ["考试", "考研"],  # 教育核心
    "it": ["编程", "算法"],  # 互联网技术核心
    "manage": ["管理", "职场"],  # 管理/职场核心
    "science": ["科学", "实验"],  # 科学核心
    "design": ["设计", "UI"],  # 设计核心

    # 社会/其他类
    "news": ["新闻", "时政"],  # 新闻核心
    "sports": ["体育", "比赛"],  # 体育核心
    "sex": ["情感", "婚恋"],  # 情感/婚恋核心
    "mass_communication": ["传媒", "广告"],  # 传媒核心
    "unknown": ["其他", "未知"]  # 兜底标签
}


# ===================== 核心自动挖掘函数 =====================
def calc_tf_idf(corpus, all_word_count):
    """计算词的TF-IDF（相关性）：衡量词对某类标签的专属程度"""
    tf_idf = {}
    total_docs = len(corpus)
    word_count = Counter()
    # 统计当前类的词频
    for doc in corpus:
        words = jieba.lcut(doc.strip())
        word_count.update(words)
    # 计算TF-IDF
    for word, count in word_count.items():
        # TF = 词在当前类的出现次数 / 当前类总词数
        tf = count / sum(word_count.values())
        # IDF = log(总类数 / (包含该词的类数 + 1)) → 越稀有越重要
        df = sum(1 for w, c in all_word_count.items() if word in w) + 1
        idf = total_docs / df
        tf_idf[word] = tf * idf
    return tf_idf


def auto_extract_core_entities(df_train):
    """自动挖掘每类标签的核心实体：频率+相关性+共现"""


    # 1. 初始化：按标签分组文本
    label_docs = defaultdict(list)
    all_word_count = defaultdict(Counter)  # 所有类的词频
    stop_words = {'的', '了', '是', '我', '你', '他', '这', '那', '就', '都', '而', '及', '与',
                  '在', '有', '无', '能', '可', '会', '要', '将', '已', '未', '和', '或', '但',
                  '也', '还', '只', '又', '很', '更', '最', '不', '没', '着', '过', '呢', '吗',
                  '吧', '啊', '哦', '嗯', '哈', '唉', '喂', '嗨', '哦', '呃', '嘛', '呗', '咯'}

    # 2. 统计所有类的词频
    for label in LABEL_LIST:
        docs = df_train[df_train["label"] == label]["text"].dropna().tolist()
        label_docs[label] = docs
        word_count = Counter()
        for doc in docs:
            words = jieba.lcut(doc.strip())
            word_count.update([w for w in words if len(w) >= 2 and w not in stop_words])
        all_word_count[label] = word_count


    # 3. 计算每类的核心实体（频率+相关性）
    core_entities = defaultdict(set)
    total_labels = len(LABEL_LIST)
    for label, docs in label_docs.items():
        if not docs:
            continue
        # 3.1 计算当前类的TF-IDF（相关性）
        tf_idf = calc_tf_idf(docs, all_word_count)
        # 3.2 筛选：词频≥阈值 + 相关性≥阈值 + 非停用词 + 非纯数字
        for word, score in tf_idf.items():
            word_freq = all_word_count[label][word]


        # 在auto_extract_core_entities函数里，加一个过滤列表

        # 3.2 筛选：词频≥阈值 + 相关性≥阈值 + 非停用词 + 非纯数字 + 非年份
        FILTER_BLACKLIST = {
            # 年份/数字
            "2010", "2011", "2012", "2013", "2014", "2015", "12", "365", "3D", "E3", "2012.4", "2012.5",
            # 碎片化医疗词
            "已致", "例甲流", "人死于", "防甲流", "例人",
            # 地理冗余词（按需筛选，若不需要地理词则加入）
            "北京", "上海", "广东", "美国", "日本", "英国", "韩国", "香港", "台湾",
            # 数字单位
            "GHz", "8G", "4.0", "1GHz", "4.3", "1.5", "1.6", "2.0", "3.0", "1.4", "1.5", "8G", "4S", "iPhone4",
            "iPhone4S","第一","一起","一个","十个","一岁","一周","五个","二号"
        }
        GEO_WORDS = {"北京", "上海", "广东", "江苏", "浙江", "河南", "湖北", "湖南",
                     "美国", "日本", "英国", "韩国", "香港", "台湾", "安徽", "四川", "重庆"}
        for word, score in tf_idf.items():
            word_freq = all_word_count[label][word]
            # 原过滤条件补充（新增匹配带小数点的数字，如2012.4、4.0）
            if (word_freq >= MIN_WORD_FREQ and
                    score >= CORR_THRESHOLD and
                    len(word) >= 2 and
                    word not in stop_words and
                    not re.match(r'^\d+$', word) and  # 排除纯数字（1234）
                    not re.match(r'^\d{4}$', word) and  # 排除4位年份（2013）
                    not re.match(r'^\d{2}$', word) and  # 排除2位数字（12）
                    not re.match(r'^\d+\.\d+$', word) and  # 新增：排除带小数点的数字（2012.4、4.0）
                    not re.match(r'^\d+[a-zA-Z]+$', word) and  # 新增：排除数字+字母（8G、1GHz）
                    not re.match(r'^[a-zA-Z]+\d+$', word) and  # 新增：排除字母+数字（iPhone4、E3）
                    word not in FILTER_BLACKLIST and word not in GEO_WORDS):  # 兜底黑名单
                core_entities[label].add(word)

        # 3.3 共现扩实体：找和种子词常共现的词
        if label in SEED_WORDS:
            seed_words = SEED_WORDS[label]
            co_occur = Counter()
            for doc in docs:
                words = jieba.lcut(doc.strip())
                words = [w for w in words if len(w) >= 2 and w not in stop_words]
                # 统计和种子词共现的词
                for seed in seed_words:
                    if seed in words:
                        co_occur.update([w for w in words if w != seed])
            # 共现次数≥3的词加入核心实体
            for word, count in co_occur.most_common(10):  # 取前10个共现词
                if count >= 3 and word not in core_entities[label]:
                    core_entities[label].add(word)

    # 4. 合并手动白名单（补漏）
    for label, words in MANUAL_WHITELIST.items():
        core_entities[label].update(words)

    # 5. 整理为全局核心实体列表
    all_core_entities = set()
    for label, words in core_entities.items():
        all_core_entities.update(words)
    return core_entities, all_core_entities


def load_train_data():
    """加载训练集"""
    if not os.path.exists(CSV_OUTPUT_PATH):
        print(f"❌ 未找到训练集文件：{CSV_OUTPUT_PATH}")
        sys.exit(1)
    df_train = pd.read_csv(CSV_OUTPUT_PATH, encoding="utf-8-sig")
    print(f"✅ 加载训练集完成，共{len(df_train)}条数据")
    return df_train


def build_entity2label(core_entities):
    """构建实体-标签映射：一个实体只绑定最相关的标签"""
    entity2label = {}
    # 先统计每个实体在各标签的出现次数
    entity_label_count = defaultdict(Counter)
    for label, words in core_entities.items():
        for word in words:
            entity_label_count[word][label] += 1
    # 绑定最相关的标签
    for entity, count in entity_label_count.items():
        entity2label[entity] = max(count, key=count.get)
    # 手动修正（兜底）
    manual_correct = {
        "病例": "health", "治疗": "health", "体检": "health",
        "电影": "movie", "导演": "movie",
        "旅游": "travel", "酒店": "travel",
        "星座": "constellation", "运势": "constellation",
        "剧集": "drama", "戏剧": "drama", "网剧": "drama",
        # 新增tv标签强制绑定
        "电视": "tv", "卫视": "tv", "收视率": "tv"
    }
    for entity, label in manual_correct.items():
        entity2label[entity] = label
    return entity2label


def save_results(core_entities, all_core_entities, entity2label):
    """保存实体列表和实体-标签映射"""
    # 保存核心实体列表
    os.makedirs(os.path.dirname(KG_ENTITY_PATH), exist_ok=True)
    pd.DataFrame({"entity": list(all_core_entities)}).to_csv(KG_ENTITY_PATH, index=False, encoding="utf-8-sig")
    print(f"✅ 自动挖掘核心实体完成，共{len(all_core_entities)}个")

    # 保存实体-标签映射
    entity2label_path = os.path.join(BASE_DIR, "kg/triples/entity2label.csv")
    os.makedirs(os.path.dirname(entity2label_path), exist_ok=True)
    df = pd.DataFrame(list(entity2label.items()), columns=["entity", "label"])
    df.to_csv(entity2label_path, index=False, encoding="utf-8-sig")
    print(f"✅ 实体-标签映射保存完成，路径：{entity2label_path}")

    # 打印每类标签的核心实体（便于检查）
    for label, words in core_entities.items():
        if words:
            print(f"📌 {label}类核心实体：{', '.join(words)}")


# ===================== 主函数 =====================
if __name__ == "__main__":
    # 1. 加载数据
    df_train = load_train_data()
    # 2. 自动挖掘核心实体（频率+相关性+共现）
    core_entities, all_core_entities = auto_extract_core_entities(df_train)
    # 3. 构建实体-标签映射
    entity2label = build_entity2label(core_entities)
    # 4. 保存结果
    save_results(core_entities, all_core_entities, entity2label)