def tokenize(text: str) -> list[str]:
    """共用的中文分词函数，确保训练和推理时序列化路径一致。

    ⚠️ 这个函数被 v2 模型的 pickle 按名字引用（`TfidfVectorizer.tokenizer=tokenize`），
    改它的行为会让已发布的 v2 模型分数静默漂移。要换分词策略请新增函数，不要改这里。
    jieba 只在真正调用时导入，因此 v8 不需要安装 jieba 也能加载模型。
    """
    import jieba

    return jieba.lcut(text)


def tokenize_drop_space(text: str) -> list[str]:
    """v3 用：丢掉纯空白 token。

    jieba 对英文会吐出 ' ' 这类纯空格 token，TF-IDF 的 (1,2)-gram 于是把
    'How' + ' ' 拼成 'How  ' 这种噪声特征，把真正的词组合淹掉。
    去掉之后英文侧的 bigram 才是 'How can' 这种有意义的组合。
    """
    import jieba

    return [tok for tok in jieba.lcut(text) if tok.strip()]


def tokenize_word_punct(text: str) -> list[str]:
    """v5 候选：不依赖 jieba 的标准词+标点分词（等价于 sklearn 默认思路）。

    `\\w+` 取连续字母数字/下划线（含 CJK 连续串），`[^\\w\\s]` 把每个标点/符号
    单独作为 token；统一小写。英文侧与 jieba 去空格效果接近，但保留标点信号，
    且训练无需 jieba。注意：中文连续串会被当作一个 token，中文泛化未量化。
    """
    import re

    return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)
