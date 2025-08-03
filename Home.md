# Welcome to the recsys wiki!

# 1. 项目背景
> 注：本项目不涉及具体的深度学习背景知识部分，这部分可以参考其它教程或教科书。

本项目（recsys）希望以一个具体的 Kaggle 比赛为切入点，让大家可以动手进行深度学习模型的训练、调优，并通过不断优化模型的形式理解深度模型做推荐项目的基本原理。

# 2. 比赛信息
> 比赛链接 https://www.kaggle.com/c/avazu-ctr-prediction/data

这是一个典型的点击率预测（Click-Through Rate, CTR）任务，数据结构和字段设计也比较常见。

目标：预测广告是否被点击（click=1），即构建一个二分类模型，输出每条广告展示的点击概率。

训练集：10 天的点击数据，包含点击和未点击样本，但非点击样本经过了采样（subsample），需要注意样本不均衡问题。

测试集：第 11 天的广告展示数据，用来预测点击概率。

评价指标：Kaggle CTR 任务通常用 AUC（Area Under ROC Curve）或 logloss，本题目采用 logloss 评估。

| 字段名           | 说明                           | 类型         | 备注                          |
|------------------|--------------------------------|--------------|-------------------------------|
| id               | 广告唯一标识符                  | 字符串/数值  | 用于提交和匹配                |
| click            | 是否点击（目标变量）            | 0/1          | 训练集有，测试集无            |
| hour             | 时间戳，格式YYMMDDHH           | 数值/字符串  | 可以拆分出日期、小时等时间特征|
| C1               | 匿名类别变量                   | 类别         | 需要编码                      |
| banner_pos       | 广告位位置                     | 类别         | 可能是广告在页面的位置        |
| site_id          | 网站ID                        | 类别         | 可能是广告展示站点            |
| site_domain      | 网站域名                      | 类别         | 可能是站点的顶级域名          |
| site_category    | 网站类别                      | 类别         | 站点所属类别                  |
| app_id           | 应用ID                        | 类别         | 广告展示的应用                |
| app_domain       | 应用域名                      | 类别         | 应用的顶级域名                |
| app_category     | 应用类别                      | 类别         | 应用所属类别                  |
| device_id        | 设备ID                       | 类别         | 可能是用户设备标识            |
| device_ip        | 设备IP                       | 类别         | 可能用于地理位置推断          |
| device_model     | 设备型号                      | 类别         | 设备硬件信息                  |
| device_type      | 设备类型                      | 类别         | 手机、平板、PC等              |
| device_conn_type | 设备连接类型                 | 类别         | 网络连接类型（wifi、4G等）    |
| C14-C21          | 匿名类别变量                   | 类别         | 需要编码                      |

# 3. 题目数据
题目给出了训练集和测试集数据，我们直接下载到项目目录里。

解压缩后是三个文件：`train`、`test`、`sampleSubmission`，均为 csv 格式，为了方便我把文件末尾加了 `.csv`。

然后把三个文件挪到项目的 `data` 目录下：
```
data/train.csv
data/test.csv
data/sampleSubmission.csv
```
训练集大小为 5.9G，测试集大小为 673M

## 3.1 训练集数据格式
HEAD 命令看一下前三行：
```bash
HEAD -n 3 train.csv
```
```bash
id,click,hour,C1,banner_pos,site_id,site_domain,site_category,app_id,app_domain,app_category,device_id,device_ip,device_model,device_type,device_conn_type,C14,C15,C16,C17,C18,C19,C20,C21
1000009418151094273,0,14102100,1005,0,1fbe01fe,f3845767,28905ebd,ecad2386,7801e8d9,07d7df22,a99f214a,ddd2926e,44956a24,1,2,15706,320,50,1722,0,35,-1,79
10000169349117863715,0,14102100,1005,0,1fbe01fe,f3845767,28905ebd,ecad2386,7801e8d9,07d7df22,a99f214a,96809ac8,711ee120,1,0,15704,320,50,1722,0,35,100084,79
```
可以看到是带标题列的 csv 格式，train 和 test 的区别仅仅是 test 数据集没有 `click` 数据，需要我们通过程序给出 `click` 的概率，并提交到网站上评分。
## 3.2 提交数据格式
提交的数据只需要包含两列，`id` 列和点击概率。这里官方给出了一个例子，同样 `head` 命令看一下：
```bash
head -n 3 sampleSubmission.csv
```
```
id,click
10000174058809263569,0.5
10000182526920855428,0.5
```
## 3.3 结果评估
> Submissions are evaluated using the [Logarithmic Loss](https://www.kaggle.com/wiki/LogarithmicLoss) (smaller is better).

它衡量的是你的模型预测出的“点击概率”与真实发生的“点击/未点击”事件之间的差距。
- 如果一个广告真的被点击了（真实标签=1），你模型给出的点击概率越高，你的损失就越小。
- 如果一个广告没有被点击（真实标签=0），你模型给出的点击概率越低，你的损失也越小。

Logloss 的另一个好处是，不只是看模型猜对没有，更要看模型有多自信。Log Loss 的核心思想可以用一句话概括：
> 你对正确答案的预测概率越高，你的得分（损失）就越低；反之，你对正确答案的预测概率越低（或者说，你越自信地犯错），你的得分（损失）就越高。

举个🌰：假设有两个广告位，一个被点击了，一个没被点击。我们来看看两个模型谁更优秀。

| 广告位 | 真实行为 | 模型 A (预测点击概率) | 模型 B (预测点击概率) |
| :--- | :--- | :--- | :--- |
| 广告 1 | **点击 (y=1)** | 0.9 (90%会点) | 0.6 (60%会点) |
| 广告 2 | **未点击 (y=0)** | 0.1 (10%会点) | 0.4 (40%会点) |

**模型 A 的表现：**
*   广告 1（真点了）：损失 = `-log(0.9) ≈ 0.105`。预测概率很高，损失很小，棒！
*   广告 2（没点）：损失 = `-log(1-0.1) = -log(0.9) ≈ 0.105`。预测不点的概率很高（90%），损失也很小，棒！
*   **平均损失：0.105**

**模型 B 的表现：**
*   广告 1（真点了）：损失 = `-log(0.6) ≈ 0.511`。猜对了，但不自信，损失较大。
*   广告 2（没点）：损失 = `-log(1-0.4) = -log(0.6) ≈ 0.511`。猜对了，但把握不大，损失也较大。
*   **平均损失：0.511**

**结论：** 模型 A 的 Log Loss (0.105) 远低于模型 B (0.511)，因此 **模型 A 更好** 。
## 3.4 排名系统
我们看一下 Kaggle 上排名前三的 Team 的得分情况：
<img alt="截屏2025-07-30 14 14 08" src="https://github.com/user-attachments/assets/e50806d7-7462-4beb-b209-8dbf8b28bed0" />

可以看到，前三名的 `logloss` < 0.4 ，后面我们就要一步一步通过 python + pytorch 训练深度神经网络模型，持续优化改进，拿到前三名的同样的 loss 分数。 

# 4. 数据处理
## 4.1 Pandas
刚刚是通过命令行形式看的训练数据格式，实际上要将训练数据送给深度学习的模型，需要把数据加载到内存中，并转换成特定的格式。

在加工转换的过程中，需要方便的读入 `csv` 文件，做展示和转换等操作，数据处理部分有很多开源的 python 库可以使用，这里我们首选 `pandas` 包，可以快速处理 `csv` 文件为 `DataFrame` 格式。

关于 Pandas 的详细使用可以参考官方网站或其它教程自行学习。

比如我们可以很方便的使用 pandas 读入训练文件，并取 10 行数据出来打印：

conda 环境下启动 ipython 执行：
```
In [1]: import pandas as pd
   ...: if __name__ == "__main__":
   ...:     train = pd.read_csv("data/train.csv").sample(10)
   ...:     print(train)
   ...:

                    id  click      hour    C1  banner_pos   site_id site_domain site_category    app_id  ... device_conn_type    C14  C15  C16   C17  C18   C19     C20  C21
20195746  1.218851e+19      0  14102602  1005           0  85f751fd    c4e18dd6      50e219e0  febd1138  ...                0  21611  320   50  2480    3   297  100111   61
25620898  1.673201e+18      0  14102713  1005           0  1fbe01fe    f3845767      28905ebd  ecad2386  ...                0  20108  320   50  2299    2  1327      -1   52
15664708  1.072313e+19      0  14102415  1005           0  1fbe01fe    f3845767      28905ebd  ecad2386  ...                0  15703  320   50  1722    0    35      -1   79
4437710   1.402993e+19      0  14102203  1005           0  85f751fd    c4e18dd6      50e219e0  51cedd4e  ...                0  21611  320   50  2480    3   297  100111   61
31516121  3.843940e+18      1  14102818  1005           0  5b08c53b    7687a86e      3e814130  ecad2386  ...                0  17654  300  250  1994    2    39      -1   33
25520032  6.933592e+18      0  14102712  1005           0  85f751fd    c4e18dd6      50e219e0  98fed791  ...                0  20277  320   50  2281    3    47  100182   42
14599623  8.921452e+16      0  14102408  1005           0  85f751fd    c4e18dd6      50e219e0  f0d41ff1  ...                2  16841  320   50  1884    1    43  100057   71
10941519  4.810632e+18      0  14102308  1005           0  5bcf81a2    9d54950b      f028772b  ecad2386  ...                0  20993  320   50  2369    0   809  100111   46
19881293  1.336520e+17      0  14102522  1005           0  85f751fd    c4e18dd6      50e219e0  98fed791  ...                0  19743  320   50  2264    3   427  100000   61
3161065   1.175591e+19      0  14102116  1010           1  85f751fd    c4e18dd6      50e219e0  495d447f  ...                3  16011  320   50  1769    0   673      -1  101

[10 rows x 24 columns]
```
此时 `train` 对象即为 `pandas` 的 `DataFrame` 格式，可以看到输出的结果非常清晰有格式，最后还展示了一共有 10 行数据和 24 列（特征）。

我们甚至可以挑选取用部分特征，抛弃其它特征：
```
In [4]: train[['id','click','device_id']]
Out[4]:
                    id  click device_id
20195746  1.218851e+19      0  a99f214a
25620898  1.673201e+18      0  a99f214a
15664708  1.072313e+19      0  a99f214a
4437710   1.402993e+19      0  a99f214a
31516121  3.843940e+18      1  a99f214a
25520032  6.933592e+18      0  a99f214a
14599623  8.921452e+16      0  a99f214a
10941519  4.810632e+18      0  a99f214a
19881293  1.336520e+17      0  a99f214a
3161065   1.175591e+19      0  c80556f4
```
## 4.2 准备训练数据
深度学习的输入特征数据集合和 Label 数据结合通常称之为 `x_train` 和 `y_train`，且一般为 `ndarray` 结构，通过上面的例子我们知道可以通过 Pandas 包的数据结构快速挑选几列数据，这样我们可以通过快速取 `click` 字段，然后通过调用 `values` 转换成 `numpy` 的 `ndarray` 格式，拿到 `y_train`。
```python
In [5]: y_train = train['click'].values
   ...: print(y_train)
[0 0 0 0 1 0 0 0 0 0]
```
那么 `x_train` 该如何得到呢？是否可以类似 `y_train` 一样直接调用 `.values` 即可？答案肯定是不行的，原因：

1. `values` 接口只能适用于特征里全部都是数字的特征，对于字符串类的 ID 类特征无法处理。
2. 部分特征为空值，需要做初始化操作，填充为均值或者置 0 等。

下面我们来一项一项解决。

### 4.2.1 稀疏特征处理
稀疏特征的处理方式一般有 2 种：1、One-Hot 编码模式，2、EmbeddingTable 模式（工业界常用）。本文使用 EmbeddingTable 模式，One-Hot 编码模式只作为介绍，可跳过。
#### One-Hot 编码
最常见的处理 ID 类特征的方式就是 `One-Hot` 编码模式。

假设我们有一个“最喜欢的水果”的特征，它有三个可能的取值：`苹果`、`香蕉`、`橙子`。

按照 One-Hot 编码的规则，我们首先确定总共有 3 个类别。于是，我们用一个长度为 3 的向量来表示它们。
- 苹果 的 One-Hot 编码是：`[1, 0, 0]` （向量的第1位是1，代表它是苹果）
- 香蕉 的 One-Hot 编码是：`[0, 1, 0]` （向量的第2位是1，代表它是香蕉）
- 橙子 的 One-Hot 编码是：`[0, 0, 1]` （向量的第3位是1，代表它是橙子）

“One-Hot”这个名字非常形象——在任何一个编码中，永远只有 一个（One） 位置是 “热”的（Hot，即 1）。

为了简化下数据，我们先忽略数值类特征，仅使用字符串类型的 ID 类特征。
```
features = ['device_id', 'site_id', 'app_id']
train = train[features].copy()
```
这样训练样本里就只有 3 个特征了：用户设备 ID、网站 ID 和 App ID。

然后我们借助`sklearn`包，引入`OneHotEncoder`类，该类就是封装好的快速转化 One-Hot 编码的类，我们用一个简单例子来理解下：

```
from sklearn.preprocessing import OneHotEncoder
import numpy as np
data = np.array([['Red'], ['Blue'], ['Green'], ['Blue']])
encoder = OneHotEncoder(sparse_output=False)  # 默认返回稀疏矩阵，False返回密集数组
encoded = encoder.fit_transform(data)
print(encoded)
```

输出

```
array([[0., 0., 1.],  # Red
       [1., 0., 0.],  # Blue
       [0., 1., 0.],  # Green
       [1., 0., 0.]]) # Blue

```

继续我们的代码，这里增加一个参数，`handle_unknown='ignore'`，这是为了简单起见，当测试数据中出现训练时未见过的新类别时，自动将该样本的所有对应独热编码位设为 0，而不会报错。

```
onehot_encoder = preprocessing.OneHotEncoder(handle_unknown='ignore')
onehot = onehot_encoder.fit_transform(train).toarray()
```
可以打印一下看看：
```bash
In [20]: onehot = onehot_encoder.fit_transform(train).toarray()

In [21]: onehot
Out[21]:
array([[1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1.],
       [1., 0., 1., 0., 0., 0., 0., 0., 0., 1., 0., 0.],
       [1., 0., 1., 0., 0., 0., 0., 0., 0., 1., 0., 0.],
       [1., 0., 0., 0., 0., 1., 0., 1., 0., 0., 0., 0.],
       [1., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0.],
       [1., 0., 0., 0., 0., 1., 0., 0., 1., 0., 0., 0.],
       [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.],
       [1., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0.],
       [1., 0., 0., 0., 0., 1., 0., 0., 1., 0., 0., 0.],
       [0., 1., 0., 0., 0., 1., 1., 0., 0., 0., 0., 0.]])
```
可以看到，因为我们手动挑选了 `features = ['device_id', 'site_id', 'app_id']` 三个特征， 一共有 10 行数据，onehot 编码自动帮我们生成了他们的位置信息，也就是说每一行只有 3 列是非 0 的，其它都是 0。
#### 优化内存占用
之前的数据处理和读入过程均没有刻意优化内存占用，事实上不同的数据存取和处理方案对内存的占用的差别是非常大的，比如刚刚的例子看，大量的 0 元素占据了非常多的内存。

当然这是因为我们把 one-hot 的默认的 sparse 存储转成了 `numpy` 的 `ndarray` 格式。

#### 内存数据评估
首先我们需要一个函数来评估不同数据结构和对象使用的内存情况。
```
def print_memory_usage_gb(obj, obj_name="object"):
    mem_bytes = None
    if isinstance(obj, pd.DataFrame) or isinstance(obj, pd.Series):
        mem_bytes = obj.memory_usage(deep=True).sum()
    elif issparse(obj):
        mem_bytes = obj.data.nbytes + obj.indptr.nbytes + obj.indices.nbytes
    elif isinstance(obj, np.ndarray):
        mem_bytes = obj.nbytes
    else:
        mem_bytes = asizeof.asizeof(obj)
    mem_gb = mem_bytes / (1024 ** 3)
    print(f"{obj_name} Mem used: {mem_gb:.4f} GB")
    return mem_gb
```
我们使用这个函数评估下之前读入数据的内存大小，这里笔者直接 sample 了 10 万的训练数据为例：
```
object Mem used: 14.7447 GB
```
10 万训练数据就占 14G 内存！无法在常规笔记本上一次性加载这么多训练数据。

而如果我们不转换成 ndarray，保留 onehot_encoder 的稀疏存储呢？
```
train = onehot_encoder.fit_transform(train) # not use toarray()
print_memory_usage_gb(train)
```
输出
```
object Mem used: 0.0037 GB
```
大小差几千倍，即便我们全部读入训练数据，也不占多少内存：
```python
In [21]: from scipy.sparse import issparse
In [22]: def print_memory_usage_gb(obj, obj_name="object"):
    ...:     mem_bytes = None
    ...:     if isinstance(obj, pd.DataFrame) or isinstance(obj, pd.Series):
    ...:         mem_bytes = obj.memory_usage(deep=True).sum()
    ...:     elif issparse(obj):
    ...:         mem_bytes = obj.data.nbytes + obj.indptr.nbytes + obj.indices.nbytes
    ...:     elif isinstance(obj, np.ndarray):
    ...:         mem_bytes = obj.nbytes
    ...:     else:
    ...:         mem_bytes = asizeof.asizeof(obj)
    ...:     mem_gb = mem_bytes / (1024 ** 3)
    ...:     print(f"{obj_name} Mem used: {mem_gb:.4f} GB")
    ...:     return mem_gb
    ...:

In [23]:

In [23]: train = pd.read_csv(
    ...:         "data/train.csv",
    ...:         usecols=['device_id', 'site_id', 'app_id', 'click']
    ...:     )

In [24]: train = onehot_encoder.fit_transform(train) # not use toarray()

In [25]: print_memory_usage_gb(train)
```
输出
```
object Mem used: 1.9579 GB
```
#### 优化读入数据
刚刚的例子展示了稀疏矩阵和稠密矩阵内存占用大小的差别，以及如何输出内存占用，现在我们一步一步来重头优化数据。我们是从 csv 文件读入，处理成 Pandas 的 DataFrame 结构，这里可以做几点优化：

1. 只读入指定几列，把不需要的特征在读入的时候就丢掉。
2. 指定数据类型，明确指定每列的数据类型，避免 Pandas 自动用默认的 `int64`、`float64` 或 `object`，比如整数列如果数值范围小，可以用 `int8`、`int16`，浮点数可以用 `float32`，字符串类别列可以先用 `category` 类型，节省大量内存。

改造前函数:

```
train = pd.read_csv("data/train.csv")
print_memory_usage_gb(train)
```
输出
```
object Mem used: 26.5449 GB
```
改造后函数:
```
dtype_dict = {
    'device_id': 'category',
    'site_id': 'category',
    'app_id': 'category',
    'click': 'int8',
}
train = pd.read_csv("train_sample.csv", dtype=dtype_dict,usecols=['device_id', 'site_id', 'app_id', 'click'])
print_memory_usage_gb(train)
```
输出
```
object Mem used: 0.5657 GB
```
优化了 52 倍内存占用，读入全部数据后是 0.5 GB，完全可接受。

#### Embedding Table
工业界还有更节省内存的方式，叫做 Embedding Table。

Embedding Table 的设计核心是：把超大规模稀疏 ID 特征映射为低维稠密向量，高效查表、可学习、是现代推荐系统/CTR/NLP等场景不可或缺的基础设施。

最基本的核心思想是将某个稀疏特征如 （ID = XXX），映射成一个编号（如编号 10），然后根据编号 10 ，用一组参数表达这个 ID 的信息（常见比如 32 维的向量），当然也可以设置 1 维，这样就等于之前的实现一样，只不过是通过查 table 的方式拿到这个参数信息。

`sklearn` 的 `OrdinalEncoder` 实现了 Embedding Table 的基础处理逻辑，我们先看一下例子代码：
```
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
df = pd.DataFrame({
    'color': ['red', 'green', 'blue', 'green', 'red', 'blue'],
    'city': ['Beijing', 'Shanghai', 'Beijing', 'Guangzhou', 'Shanghai', 'Beijing']
})
encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

encoder.fit_transform(df)

```
输出
```
array([[2., 0.],
       [1., 2.],
       [0., 0.],
       [1., 1.],
       [2., 2.],
       [0., 0.]])
```
- 对于每一列，OrdinalEncoder 会找到所有出现过的唯一值，并按出现顺序（或字母顺序）分配编号（从0开始）。
- 比如：
  - `color` 列的唯一值：`['blue', 'green', 'red']`，编码分别为 0, 1, 2
  - `city` 列的唯一值：`['Beijing', 'Guangzhou', 'Shanghai']`，编码分别为 0, 1, 2
```
   color      city
0    red   Beijing      → [2, 0]
1  green  Shanghai      → [1, 2]
2   blue   Beijing      → [0, 0]
3  green  Guangzhou     → [1, 1]
4    red  Shanghai      → [2, 2]
5   blue   Beijing      → [0, 0]

```
然后，如果默认情况下，用 `.transform()` 遇到新类别（没见过的 ID）会报错。可以通过设置 unk 处理方式来统一将 unk 值指定为 -1：
```
encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
```

这样节省内存吗？

当然！OrdinalEncoder 的原理只是把每个类别值映射为一个整数编号（如 0, 1, 2, ...）
- 它内部只存储每个特征所有唯一类别值的列表，比如 `['A', 'B', 'C', ...]`。
- 这样做的内存消耗非常小（只和类别数量有关），比如1万个类别也只是存1万个字符串而已。
- 即便1个特征有 100 万种 ID，`OrdinalEncoder` 只存这 100万个字符串（或数字），大概几十MB内存。

我们改造下代码：
```python
In [48]: dtype_map = {
    ...:         'id': str,
    ...:         'device_id': 'category',
    ...:         'site_id': 'category',
    ...:         'app_id': 'category',
    ...:         'click': 'int8',
    ...:     }

In [49]: train = pd.read_csv(
    ...:         "data/train.csv",
    ...:         dtype=dtype_map,
    ...:         usecols=['device_id', 'site_id', 'app_id', 'click']
    ...:     )

In [50]: cat_features = ['device_id', 'site_id', 'app_id']
    ...:
    ...: train_df = train[cat_features].copy()

In [51]: print_memory_usage_gb(train_df)
object Mem used: 0.5657 GB
Out[51]: 0.5656580403447151

In [52]: encoder = OrdinalEncoder(
    ...:         handle_unknown="use_encoded_value", unknown_value=-1)

In [54]: train_df[cat_features] = encoder.fit_transform(
    ...:         train_df[cat_features].astype(str))

In [55]: print_memory_usage_gb(train_df)
object Mem used: 0.9037 GB

In [56]: train_df.sample(1)
Out[56]:
         device_id  site_id  app_id
8394006  1780272.0   2494.0  6124.0
```
从输出可以看到，全部训练数据占 0.9G 内存，一共选了 3 个特征，sample 一个数据显示单个样本记录了每个特征的编号。其中 device id 已经到 170 万的编号了，证明用户规模还是蛮大的。

### 4.2.2 完整数据处理
模型输入的数据除了 Embedding 的编码信息外，还需要每个特征的维度数量，这里因为 `scipy` 的编码是从 0 开始的，模型输入的特征量是自然计数，所以要在原本的每个特征的 num 量上加一，同时对位置特征我们也统一需要一个占位的归到一类，所以特征量再加一。
```
# +1 for 0-index, +1 for OOV
field_dims = {feat: int(train_df[feat].max()) + 2 for feat in cat_features}
```
上面代码就是遍历每个类别特征，产出一个字典，key 是特征名称，value 是编码量（统一+2）

最后我们对测试集中 OOV 这类未见过的特征，设为最大编号（训练集肯定都见过，所以处理 test 集合即可）。
```
# OOV 这类未见过的特征，设为最大编号。
for feat in cat_features:
    test_df[feat] = test_df[feat].replace(-1, field_dims[feat] - 1)
```

至此完成的数据预处理逻辑都讲解完了，完整的代码如下：
```
import numpy as np
import pandas as pd
import torch
from torch import nn, optim
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import roc_auc_score
from torchviz import make_dot

def preprocess_data_with_ordinal_encoder(train_df, test_df, cat_features):
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1)
    train_df[cat_features] = encoder.fit_transform(
        train_df[cat_features].astype(str))
    test_df[cat_features] = encoder.transform(
        test_df[cat_features].astype(str))
    # +1 for 0-index, +1 for OOV
    field_dims = {feat: int(train_df[feat].max()) + 2 for feat in cat_features}
    # OOV 这类未见过的特征，设为最大编号。
    for feat in cat_features:
        test_df[feat] = test_df[feat].replace(-1, field_dims[feat] - 1)
    return train_df, test_df, field_dims

def main():
    # Preprepare Data start
    dtype_map = {
        'id': str,
        'device_id': 'category',
        'site_id': 'category',
        'app_id': 'category',
        'click': 'int8',
    }

    train = pd.read_csv(
        "data/train.csv",
        dtype=dtype_map,
        usecols=['device_id', 'site_id', 'app_id', 'click']
    )

    test = pd.read_csv(
        "data/test.csv",
        dtype=dtype_map,
        usecols=['id', 'device_id', 'site_id', 'app_id']
    )

    cat_features = ['device_id', 'site_id', 'app_id']

    x_train = train[cat_features].copy()
    x_test = test[cat_features].copy()
    y_train = train['click'].values
    x_train, x_test, field_dims = preprocess_data_with_ordinal_encoder(
        x_train, x_test, cat_features)
    
    # Preprepare Data End
    print("Train sampe:")
    print(x_train.sample(3))
    print("Test sample:")
    print(x_test.sample(3))
    print("field_dims : ", field_dims)
    print("Label sample: ")
    print(y_train[:3])
```
输出：
```
Train sample:
          device_id  site_id  app_id
11448125  1780272.0    194.0  7884.0
15377795  1780272.0    582.0  7884.0
15367897  1780272.0   2494.0  1888.0
Test sample:
         device_id  site_id  app_id
1938449  1780272.0   2741.0  7884.0
1171808  1780272.0   1753.0  7884.0
1320230  1780272.0    975.0  7884.0
field_dims :  {'device_id': 2686409, 'site_id': 4738, 'app_id': 8553}
Label sample: 
[0 0 0]
```
可以看到，我们将训练、测试和 label 数据准备好了，device_id 一共 260 万维，site_id 4738 维，app_id 8553 维。

事实上，工业界一般也是这样进行存储特征和查询参数的，一般由各个公司的架构师们实现一个高性能的大规模的参数服务器（Parameter Server），简称为 PS. 如果一个 APP 的用户量是 260 万，那么 UserID 特征就有 260 万维，且会随着用户增长不断增加，有的 APP 甚至有上亿、10亿维度。

# 5. 逻辑回归
数据处理完成了，从本节开始，我们将开始动手将刚刚的处理好的数据，利用 PyTorch 来构造和训练神经网络模型，并产出最后结果提交到 Kaggle 平台上获得得分。

PyTorch 的基本语法和教程可以参考其它教程，本文不过多阐述。那么模型应该选择什么呢？答案是「逻辑回归」，这个最简单也是最经典的模型甚至是神经网络的基本构造单元（如常见的 DNN 的一个 neuron 如果激活函数使用 sigmoid，其实就是一个简单的逻辑回归逻辑）。它的思想简单、计算快、效果也不错，所以是机器学习里非常经典和常用的入门模型。

那么 PyTorch 如何实现逻辑回归呢？
## 5.1 最简单的 LR 模型
我们先手动构造一批假设数据绑住理解，假设我们有 3 个样本， 2 个特征：
```
X_train = torch.tensor([[1.0,0.0],
                        [1.0,1.0],
                        [0.0,1.0]])
y_train = torch.tensor([[0.0], [1.0], [1.0]])
```
PS：约定俗成的情况下，训练数据称之为 X，label 数据为 y。

那么，我们一共需要 3 个线性参数：`w1` 和 `w2` 以及 `bias`，也就是：

$$ z_n=w_1 \cdot x_{n1} + w_2 \cdot x_{n2} + b $$

然后对`z`进行 sigmoid 变换：

$$ p_n = \sigma(z_n) = \frac{1}{1 + e^{-z_n}} $$


得到 0～1 的概率值预测是否会点击，这就是我们要的结果，所以特征 1 的权重 `w1` 和特征 2 的权重 `w2` 和一个全局的权重 `b` 这三个参数就是我们要学习的参数。


注意到如果是离散特征，那么每个特征的具体值要么是 0 要么是 1，对于某个特征为 0 的样本来说，这个特征的权重在这个样本下就不需要计算了。

$$
\begin{cases}
y_1 = w_1 x_{01} + w_2 x_{02} + b \\
y_2 = w_1 x_{11} + w_2 x_{12} + b \\
y_3 = w_1 x_{21} + w_2 x_{22} + b
\end{cases}
$$

所以对于第一个样本，前向计算时是 `1 * w01 + b`，第二个样本：`1 * w01 + 1 * w02 + b`。

把 1 去掉，简化为 `w01 +b` 和 `w01 + w02 + b`。

看到没，我们实际上只需要记录 `w01` 和 `w02` 和 `b` 参数即可，那么一个模型的参数量其实就是和特征量有关，如果一个 App 的 user id 有 200 万个，那么光 User Id 一个特征就需要 200 万个参数。

这就用上了我们上一章讲到的 `Embedding Table`。

先不着急，我们先顺着简单的例子，一行一行手写一个 pytorch 实现一下：

可以给 w 初始化成一个 2 行 1 列的 Tensor：
```
In [69]: w = torch.randn((2,1), requires_grad = True)

In [70]: b = torch.randn(1, requires_grad = True)

In [71]: w
Out[71]:
tensor([[-1.1445],
        [ 0.0335]], requires_grad=True)

In [72]: b
Out[72]: tensor([0.0110], requires_grad=True)
```
```
learning_rate = 0.1
num_epochs = 100
```
```
In [71]: w
Out[71]:
tensor([[-1.1445],
        [ 0.0335]], requires_grad=True)

In [72]: b
Out[72]: tensor([0.0110], requires_grad=True)

In [73]: learning_rate = 0.1
    ...: num_epochs = 100

In [74]: logits = X_train @ w + b

In [75]: logits
Out[75]:
tensor([[-1.1335],
        [-1.1001],
        [ 0.0444]], grad_fn=<AddBackward0>)
```
```
In [77]: probs = torch.sigmoid(logits)

In [78]: probs
Out[78]:
tensor([[0.2435],
        [0.2497],
        [0.5111]], grad_fn=<SigmoidBackward0>)
```

这是正向计算，因为有了初始值，所以能前序计算 y，我们给 y 再加一个 loss function：
```
import torch.nn.functional as F
loss = F.binary_cross_entropy(probs, y_train)
```

定义 loss 函数：
```
loss = F.binary_cross_entropy(probs, y_train)
```
反向传播，计算梯度：
```
loss.backward()
```
```
In [86]: w.grad
Out[86]:
tensor([[-0.1689],
        [-0.4131]])

In [87]: b.grad
Out[87]: tensor([-0.3319])
```
更新参数（梯度下降）:
```
In [88]: with torch.no_grad():
    ...:     w -= learning_rate * w.grad
    ...:     b -= learning_rate * b.grad
    ...:

In [89]: w
Out[89]:
tensor([[-1.1276],
        [ 0.0748]], requires_grad=True)

In [90]: b
Out[90]: tensor([0.0442], requires_grad=True)
```
完整代码:
```
import torch
import torch.nn.functional as F  # 包含激活函数和损失函数

# 假设输入特征维度是3，样本数是4
X_train = torch.tensor([[1.0, 2.0, 3.0],
                        [4.0, 5.0, 6.0],
                        [7.0, 8.0, 9.0],
                        [1.0, 0.0, 1.0]])
y_train = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

# 初始化权重和偏置，设置 requires_grad=True 以便求梯度
w = torch.randn((3, 1), requires_grad=True)
b = torch.randn(1, requires_grad=True)

learning_rate = 0.1
num_epochs = 100

for epoch in range(num_epochs):
    # 1. 线性变换
    logits = X_train @ w + b  # 矩阵乘法 + 偏置
    
    # 2. 激活函数 sigmoid
    probs = torch.sigmoid(logits)
    
    # 3. 计算二元交叉熵损失
    loss = F.binary_cross_entropy(probs, y_train)
    
    # 4. 反向传播，计算梯度
    loss.backward()
    
    # 5. 更新参数（梯度下降）
    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad
    
    # 6. 梯度清零，准备下一次迭代
    w.grad.zero_()
    b.grad.zero_()
    
    if (epoch + 1) % 20 == 0:
        print(f'Epoch {epoch+1}, Loss: {loss.item():.4f}')

# 训练完成后测试
with torch.no_grad():
    test_samples = torch.tensor([[2.0, 3.0, 4.0],
                                 [0.5, 0.1, 0.2]])
    logits = test_samples @ w + b
    probs = torch.sigmoid(logits)
    predicted_labels = (probs >= 0.5).int()
    
    print("预测概率：", probs.squeeze().numpy())
    print("预测标签：", predicted_labels.squeeze().numpy())
```

## 5.2 PyTorch nn.Module

刚刚的例子是手动一步一步计算得到的 LR 模型，其实 PyTorch 中的 `torch.nn` 模块及其 `nn.Module` 封装了很多底层细节，极大简化了模型的定义、管理和训练过程。

- `nn.Module` 是所有神经网络模块（层、模型等）的基类。
- 你定义的神经网络模型通常是继承自 `nn.Module` 的子类。
- 它封装了参数管理、子模块管理、前向传播接口、模型保存加载等操作。
- 自动注册模型中的所有参数（`nn.Parameter`），方便统一管理。
- 通过 `model.parameters()` 可以迭代访问所有参数，方便传给优化器。
- 自动跟踪子模块中的参数，无需手动管理。
- 你在模型中定义的子层（如 `nn.Linear`、`nn.Conv2d` 等）自动注册为子模块。
- 通过 `model.children()` 或 `model.modules()` 可以访问所有子模块。
- 方便递归地访问和操作整个模型结构。
- 你只需重写 `forward(self, x)` 方法定义前向传播逻辑。
- 调用模型实例时（如 `output = model(input)`）会自动调用 `forward`。
- 这个机制让模型调用像函数一样简单。
- 提供 `state_dict()` 方法，返回模型所有参数和缓冲区的字典，方便保存和加载模型。
- 提供 `load_state_dict()` 方法，加载保存的参数。
- 支持模型切换训练/评估模式（`model.train()` 和 `model.eval()`），影响某些层的行为（如 Dropout、BatchNorm）。
- 可以调用 `model.to(device)` 一次性将模型所有参数和子模块移动到指定设备（CPU/GPU）。
- 方便在不同硬件环境下运行。

改写下刚刚的例子：

```
import torch
import torch.nn as nn
import torch.optim as optim

# 定义单层神经网络（逻辑回归）
class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super(LogisticRegressionModel, self).__init__()
        # 线性层：input_dim -> 1
        self.linear = nn.Linear(input_dim, 1)
    
    def forward(self, x):
        # 线性变换 + sigmoid激活函数
        out = torch.sigmoid(self.linear(x))
        return out

# 假设输入特征维度是3
input_dim = 3
model = LogisticRegressionModel(input_dim)

# 损失函数和优化器
criterion = nn.BCELoss()  # 二分类交叉熵损失
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 训练数据示例（4个样本，3个特征）
# 输入特征
X_train = torch.tensor([[1.0, 2.0, 3.0],
                        [4.0, 5.0, 6.0],
                        [7.0, 8.0, 9.0],
                        [1.0, 0.0, 1.0]])
# 标签（0或1）
y_train = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

# 训练模型
num_epochs = 100
for epoch in range(num_epochs):
    # 前向传播
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    
    # 反向传播和优化
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 20 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# 测试模型预测
with torch.no_grad():
    test_samples = torch.tensor([[2.0, 3.0, 4.0],
                                 [0.5, 0.1, 0.2]])
    predicted_probs = model(test_samples)
    predicted_labels = (predicted_probs >= 0.5).int()  # 阈值0.5分类
    
    print("预测概率：", predicted_probs.squeeze().numpy())
    print("预测标签：", predicted_labels.squeeze().numpy())

```
nn.Linear(input_dim, output_dim) 会自动做的事情：
1. 自动创建参数矩阵：
  - 权重矩阵 W，形状是 `(output_dim, input_dim)`。
  - 偏置向量 b，形状是 `(output_dim,)`。
2. 自动初始化参数：
  - 权重矩阵 W 默认使用均匀分布或其他合理的初始化方法（PyTorch 内部实现了合适的初始化策略，比如 Kaiming 初始化或者 Xavier 初始化的变种）。
  - 偏置向量 b 默认初始化为零或者接近零的值。
3. 将这些参数注册为模型的可训练参数：
  - 这样在训练时，优化器会自动更新它们。
```
import torch.nn as nn

linear = nn.Linear(3, 1)

print("权重矩阵 W：", linear.weight)
print("偏置向量 b：", linear.bias)

```
输出：
```
权重矩阵 W： Parameter containing:
tensor([[-0.2648, -0.4440, -0.1580]], requires_grad=True)
偏置向量 b： Parameter containing:
tensor([0.2084], requires_grad=True)
```

完整代码：
```
import torch
import torch.nn as nn
import torch.optim as optim

# 定义单层神经网络（逻辑回归模型）
class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super(LogisticRegressionModel, self).__init__()
        self.linear = nn.Linear(input_dim, 1)
    
    def forward(self, x):
        return torch.sigmoid(self.linear(x))

# 输入特征维度是2
input_dim = 2
model = LogisticRegressionModel(input_dim)

criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 训练数据：3个样本，每个样本2个特征
X_train = torch.tensor([[1.0, 2.0],
                        [2.0, 1.0],
                        [3.0, 4.0]])
y_train = torch.tensor([[0.0], [0.0], [1.0]])

num_epochs = 100

for epoch in range(num_epochs):
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 20 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# 测试
with torch.no_grad():
    test_samples = torch.tensor([[1.5, 2.5],
                                 [3.0, 3.0]])
    predicted_probs = model(test_samples)
    predicted_labels = (predicted_probs >= 0.5).int()
    
    print("预测概率：", predicted_probs.squeeze().numpy())
    print("预测标签：", predicted_labels.squeeze().numpy())

```
1. optimizer.zero_grad()
- 作用：清空模型所有参数的梯度（`.grad` 属性）。
- 原因：PyTorch 中梯度是累加的（每次调用 `loss.backward()`，梯度会累加到已有的梯度上），如果不清零，梯度会不断累积，导致参数更新错误。
- 总结：每次训练迭代开始前，先把上一轮计算的梯度清零，避免梯度累加。
2. loss.backward()
- 作用：执行反向传播，自动计算损失函数 `loss` 关于模型所有可训练参数的梯度。
- 细节：
  - PyTorch 会根据计算图，利用链式法则自动计算每个参数的梯度。
  - 计算结果存储在对应参数的 `.grad` 属性中。
- 总结：根据当前模型输出和目标值，计算每个参数的梯度，用于后续更新。
3. optimizer.step()
- 作用：根据计算得到的梯度，更新模型参数。
- 细节：
  - 优化器（如 SGD、Adam）会根据梯度和学习率等超参数，调整参数值。
  - 这是训练过程中模型“学习”的关键步骤。

## 5.3 逻辑回归模型
我们用最简单的方式实现 LR，继承 `nn.Module`，因为我们对稀疏特征做了 Embedding ，为了还原 LR 的基本原理，把 dims 设置为 1， 这样一个稀疏特征就只对应一个实数值，将所有输入直接过一层 sigmoid 就可。
```
class EmbeddingLR(nn.Module):
    def __init__(self, field_dims):
        """
        用 Embedding lookup 方式实现逻辑回归，emb_dim 设置为 1
        """
        super().__init__()
        self.embeddings = nn.ModuleDict({
            field: nn.Embedding(num_embeddings, 1) for field, num_embeddings in field_dims.items()
        })
        with torch.no_grad():
            for _, emb in self.embeddings.items():
                emb.weight.fill_(1.0)
        # LR 的输入是特征数量
        input_dim = 1 * len(field_dims)
        # print('imput_dim: ', input_dim)
        self.linear = nn.Linear(input_dim, 1, bias=True)
        with torch.no_grad():
            self.linear.weight.fill_(1.0)
            self.linear.bias.fill_(0.0) # 初始化偏置为0
        self.linear.weight.requires_grad = False  # 不训练线性层权重
```
这里的 embeddings 结构是保存了每个特征的名字和特征的 `Embedding` 类，后面要用到，这里可以自己手动复制 3 行训练数据，然后改一下文件名，用这个超级迷你的数据集打印一下即可看到：
```
Train sample:
   device_id  site_id  app_id
2        1.0      0.0     1.0
1        0.0      1.0     2.0
0        0.0      0.0     0.0
Test sample:
   device_id  site_id  app_id
2        0.0      2.0     2.0
1        2.0      0.0     3.0
0        0.0      2.0     2.0
field_dims :  {'device_id': 3, 'site_id': 3, 'app_id': 4}
Label sample: 
[0 0 0]
Embeddings: 
ModuleDict(
  (device_id): Embedding(3, 1)
  (site_id): Embedding(3, 1)
  (app_id): Embedding(4, 1)
)
```
既：device_id 词表大小是 3、app_id 4，每个 device_id 映射成一个 1 维向量[1.0]。

举个例子：
```
import torch
import torch.nn as nn

emb = nn.Embedding(3, 1)  # 3个词，1 维向量

# 假设输入索引
input_indices = torch.tensor([0, 1, 2, 1])

# 通过 embedding 层得到对应的向量
output = emb(input_indices)

print("输入索引:", input_indices)
print("embedding 输出:", output)
print("输出形状:", output.shape)

```
输出
```
输入索引: tensor([0, 1, 2, 1])
embedding 输出: tensor([[-0.4240],
        [-0.5140],
        [ 1.5257],
        [-0.5140]], grad_fn=<EmbeddingBackward0>)
输出形状: torch.Size([4, 1])
```
注意到 embedding 的参数都是随机初始化的，且正常要被梯度更新和训练的，因为我们把 embedding 的向量的大小固定为了 1 维，所以这完美模拟了上章讲到的逻辑回归。

细心的朋友可能也注意到了我网络里手动设置了 `self.linear.weight.requires_grad = False  # 不训练线性层权重`。

什么是线性层权重呢，就是每个特征的权重，因为我们有 `DeviceId`,`AppID`和`SiteID` 三种特征，线性层还可以学习三个 weight，代表每个特征的重要程度，这里我简化了设置为 False，代表每个特征的重要性是一样的，当然设为 True 的话就会跟着梯度一起学习，大家可以自行对比下多 3 个参数后模型的效果。

Pytoch 的 nn module 除了初始化的 init 部分外，还需要定义好前向计算的部分（forward）。

因为我们是用 Embedding Table 方式做的，那么前向部分逻辑上应该怎么做呢？

1. 很自然想到一个样本的三个特征 ID 根据索引位置，拿到对应的 Embedding 表达，这个 Embedding 表达我们只设置了 1 维，所以只有一个参数。
2. 把三个特征的三个 1 维参数合在一起，累加。
3. 过 sigmoid 变换。

代码实现如下：
```python
def forward(self, x):
    emb_list = []
    for field in self.embeddings:
        print("Self embeddings field: \n")
        print(self.embeddings[field])
        print("x[field] : \n")
        print(x[field])
        print("type x[field] \n")
        print(type(x[field]))
        emb = self.embeddings[field](x[field])  # [batch_size, 1]
        emb_list.append(emb)
    x_emb = torch.cat(emb_list, dim=1)  # [batch_size, num_fields]
    logits = self.linear(x_emb).squeeze(1)
    prob = torch.sigmoid(logits)
    return prob
```

为了方便理解，我们还是有最迷你版的数据（该数据已经上传到 github 上 `data/train_mini.csv`），来打印和展示。

使用前面章节讲过的 `preprocess_data_with_ordinal_encoder` 处理后的数据样式：

```
def main():
    # Preprepare Data start
    dtype_map = {
        'id': str,
        'device_id': 'category',
        'site_id': 'category',
        'app_id': 'category',
        'click': 'int8',
    }

    train = pd.read_csv(
        "data/train_mini.csv",
        dtype=dtype_map,
        usecols=['device_id', 'site_id', 'app_id', 'click']
    )

    test = pd.read_csv(
        "data/test_mini.csv",
        dtype=dtype_map,
        usecols=['id', 'device_id', 'site_id', 'app_id']
    )

    cat_features = ['device_id', 'site_id', 'app_id']

    x_train = train[cat_features].copy()
    x_test = test[cat_features].copy()
    y_train = train['click'].values
    x_train, x_test, field_dims = preprocess_data_with_ordinal_encoder(
        x_train, x_test, cat_features)
```
输出
```
Train sample:
   device_id  site_id  app_id
0        0.0      0.0     0.0
1        0.0      1.0     2.0
2        1.0      0.0     1.0
Test sample:
   device_id  site_id  app_id
1        2.0      0.0     3.0
0        0.0      2.0     2.0
2        0.0      2.0     2.0
field_dims :  {'device_id': 3, 'site_id': 3, 'app_id': 4}
Label sample: 
[0 0 0]
```
然后我们写一个函数，`embedding_lr_train_predict`，输入是 x_train,x_test,y_train，filed_dims 这些信息，来完善和理解完整的训练过程。

首先需要进行设备选择和初始化，因为笔者的电脑是 mac 芯片的显卡不支持 cuda，所以实际上是用 cpu 计算了。
- 根据CUDA可用性选择计算设备（优先使用GPU）
- 初始化`EmbeddingLR`模型（需自定义实现，用于嵌入逻辑回归）
- 使用Adam优化器（学习率由参数指定）
- 定义二元交叉熵损失函数（BCELoss）
```
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = EmbeddingLR(field_dims).to(device)
optimizer = optim.Adam(model.parameters(), lr=lr)
criterion = nn.BCELoss()
```
因为我们转换完的训练数据是 Pandas 的 DataFrame 格式，需要转换成 PyTorch 的 Tensor 格式才能给模型训练，同时还要把数据移动到训练设备上（cpu）。
- 将标签转换为FloatTensor并移动到指定设备
- 将训练集和测试集的每个字段转换为LongTensor（适用于嵌入层输入）
- 获取训练样本数量
```
y_train_tensor = torch.FloatTensor(y_train).to(device)
train_tensor = {field: torch.LongTensor(x_train[field].values).to(device) for field in field_dims}
test_tensor = {field: torch.LongTensor(x_test[field].values).to(device) for field in field_dims}
n_samples = len(x_train)
```
可以手动打印下几个数据看看格式：
```
y_train tensor: tensor([0., 0., 0.])
train tensor: {'device_id': tensor([0, 0, 1]), 'site_id': tensor([0, 1, 0]), 'app_id': tensor([0, 2, 1])}
```
可以看到，train tensor 是一个 tensor ，但注意实际是 Embedding 的表达的位置编号，一共三个样本，第一个、第二个样本的 device id 是编号 0，第三个样本的编号是 1。

我们 mini 数据的格式是这样：
```
click,site_id,app_id,device_id
0,85f751fd,d36838b1,a99f214a
0,e151e245,ecad2386,a99f214a
0,85f751fd,e2fcccd2,b983ca04
```
第一个和第二个样本的 device id 都是 a99f214a，第三个样本的 device id 是 b983ca04 这样。

test tensor 格式一样。

然后我们构造训练的部分：
- 外层循环控制训练轮次
- 内层循环实现随机打乱的批量训练：
  - 生成随机索引排列
  - 按批次切分数据
  - 前向传播计算输出
  - 计算损失并反向传播
  - 更新模型参数
- 每轮结束后打印训练损失
```
print("Starting training...")
for epoch in range(epochs):
    permutation = torch.randperm(n_samples)
    for i in range(0, n_samples, batch_size):
        indices = permutation[i:i+batch_size]
        batch_x = {field: val[indices]
                   for field, val in train_tensor.items()}
        batch_y = y_train_tensor[indices]
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
    model.train()
```
`torch.randperm(n_samples)` 是 PyTorch 中的一个函数，作用是生成一个长度为 `n_samples` 的随机排列的整数序列。

在训练神经网络时，为了避免模型过拟合于数据的顺序，通常会在每个 epoch 开始前打乱数据的索引，这样分割出来的 mini batch 数据也是每轮随机的。

batch_x 是每轮下每个 mini batch 的训练数据。

我们来看一下 batch_x 的数据格式：
```
{'device_id': tensor([0, 1, 0]), 'site_id': tensor([1, 0, 0]), 'app_id': tensor([2, 1, 0])}
```
然后我们看到把 batch_x 可以给到 model：
```
outputs = model(batch_x)
```
这一步实际上就是调用了 Model 里的 forward 函数。

在 PyTorch 中，当你给一个 `nn.Module`（比如你的模型）传入一个 batch 的输入时，PyTorch 会自动调用你在模型里重写的 `forward` 方法。这个过程是自动发生的，不需要你手动去调用 `forward`。

我们再回顾一下 forward 的代码：
```
def forward(self, x):
    emb_list = []
    for field in self.embeddings:
        emb = self.embeddings[field](x[field])  # [batch_size, 1]
        emb_list.append(emb)
    x_emb = torch.cat(emb_list, dim=1)  # [batch_size, num_fields]
    logits = self.linear(x_emb).squeeze(1)
    prob = torch.sigmoid(logits)
    return prob
```
去掉了 print 的逻辑后，我们来解释下。

首先，field = 特征，也就是三个， device_id / site_id / app_id

`x[field]` 是渠道对应的 tensor 格式的编号。

self.embeddings 是记录的每个 ID 的编号 -> Embedding 的字典，因为每个 ID 下我们初始的 Embedding 长度为 1，所以在这个例子里代表每个 ID 学习到的唯一参数。
```
emb_list = []
for field in self.embeddings:
    emb = self.embeddings[field](x[field])  # [batch_size, 1]
    emb_list.append(emb)
```
这一段代码就是根据 ID 信息去字典里拿到每个批次的样本下每个 ID 的参数信息并合并。

打印一下 emb_list：
```
[tensor([[0.9900],
        [1.0000],
        [0.9900]], grad_fn=<EmbeddingBackward0>),
tensor([[1.0000],
        [0.9900],
        [1.0000]], grad_fn=<EmbeddingBackward0>),
tensor([[0.9900],
        [1.0000],
        [0.9900]], grad_fn=<EmbeddingBackward0>)]
```
三个样本，三个 tensor，每个 tensor shape 是 1 * 3，也就是 3 个特征的 Embedding，长度都是 1 维。

然后通过
```
torch.cat(emb_list, dim=1)
```
将三个样本按列维度进行拼接，拼接后数据为：
```
tensor([[0.9900, 1.0000, 0.9900],
        [1.0000, 0.9900, 1.0000],
        [0.9900, 1.0000, 0.9900]], grad_fn=<CatBackward0>)
```
然后调用 linear 内置函数，算出 logits，其实就是加和：`logits = self.linear(x_emb)`

结果为：
```
tensor([[0.9900, 1.0000, 0.9900],
        [1.0000, 0.9900, 1.0000],
        [0.9900, 1.0000, 0.9900]], grad_fn=<CatBackward0>)
logits tensor([[2.9700],
        [2.9800],
        [2.9700]], grad_fn=<AddmmBackward0>)
```
然后 `.squeeze(1)` 表示只尝试去掉第1个维度（dim=1）上长度为1的维度。得到三个 sum 的实数值。

最后调用 torch.sigmoid(logits) 对三个结果进行 sigmoid 变换。

这里注意下：
```
logits = self.linear(x_emb).squeeze(1)
```
当调用 `self.linear(x_emb)` 时，PyTorch 会自动做如下运算：
```
output = x_emb @ weight.T + bias
```
也就是说，bias 会自动加到输出上，不需要手动加。

最终完整的模型代码如下：
```python
class EmbeddingLR(nn.Module):
    def __init__(self, field_dims):
        """
        用 Embedding lookup 方式实现逻辑回归，emb_dim 设置为 1
        """
        super().__init__()
        self.embeddings = nn.ModuleDict({
            field: nn.Embedding(num_embeddings, 1) for field, num_embeddings in field_dims.items()
        })
        with torch.no_grad():
            for _, emb in self.embeddings.items():
                emb.weight.fill_(1.0)
        # LR 的输入是特征数量
        input_dim = 1 * len(field_dims)
        self.linear = nn.Linear(input_dim, 1, bias=True)
        with torch.no_grad():
            self.linear.weight.fill_(1.0)
            self.linear.bias.fill_(0.0)  # 初始化偏置为0
        self.linear.weight.requires_grad = False  # 不训练线性层权重
    
    
    def forward(self, x):
        emb_list = []
        for field in self.embeddings:
            emb = self.embeddings[field](x[field])  # [batch_size, 1]
            emb_list.append(emb)
        x_emb = torch.cat(emb_list, dim=1)  # [batch_size, num_fields]
        logits = self.linear(x_emb).squeeze(1)
        prob = torch.sigmoid(logits)
        return prob
```

后面的步骤就简单了，调用前向推理拿到概率后，就可以衡量具体的损失，然后更新梯度，不停循环重复一定轮次后结束训练：
```
outputs = model(batch_x)
loss = criterion(outputs, batch_y)
loss.backward()
optimizer.step()
```
完整代码如下：
```
def embedding_lr_train_predict(
    x_train: pd.DataFrame, y_train: np.ndarray, x_test: pd.DataFrame, field_dims,
    emb_dim=1, epochs=1, batch_size=64, lr=0.001
) -> np.ndarray:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EmbeddingLR(field_dims).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    y_train_tensor = torch.FloatTensor(y_train).to(device)
    train_tensor = {field: torch.LongTensor(
        x_train[field].values).to(device) for field in field_dims}
    test_tensor = {field: torch.LongTensor(
        x_test[field].values).to(device) for field in field_dims}
    n_samples = len(x_train)
    for epoch in range(epochs):
        permutation = torch.randperm(n_samples)
        for i in range(0, n_samples, batch_size):
            indices = permutation[i:i+batch_size]
            batch_x = {field: val[indices]
                       for field, val in train_tensor.items()}
            batch_y = y_train_tensor[indices]
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
        model.train()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")
    
    print("Predicting on test data...")
    print_model_params_torch(model)
    with torch.no_grad():
        pred = model(test_tensor).cpu().numpy().flatten()
        print("Prediction completed.")
    return pred
```
训练完成后，调用 model，把测试数据传进去，预估的结果展开，这样就写完了所有训练和预测的逻辑。

我们看一下用 mini 版数据完整的输出。
```
Train sample:
   device_id  site_id  app_id
2        1.0      0.0     1.0
0        0.0      0.0     0.0
1        0.0      1.0     2.0
Test sample:
   device_id  site_id  app_id
2        0.0      2.0     2.0
1        2.0      0.0     3.0
0        0.0      2.0     2.0
field_dims :  {'device_id': 3, 'site_id': 3, 'app_id': 4}
Label sample: 
[0 0 0]
Epoch 1/10, Loss: 3.048588
Epoch 2/10, Loss: 3.044778
Epoch 3/10, Loss: 3.040968
Epoch 4/10, Loss: 3.037160
Epoch 5/10, Loss: 3.033353
Epoch 6/10, Loss: 3.029545
Epoch 7/10, Loss: 3.025738
Epoch 8/10, Loss: 3.021935
Epoch 9/10, Loss: 3.018130
Epoch 10/10, Loss: 3.014328
Predicting on test data...
Model params: 
embeddings.device_id.weight shape: (3, 1)
[[0.99000067]
 [0.99000067]
 [1.        ]]
embeddings.site_id.weight shape: (3, 1)
[[0.99000067]
 [0.99000067]
 [1.        ]]
embeddings.app_id.weight shape: (4, 1)
[[0.99000067]
 [0.99000067]
 [0.99000067]
 [1.        ]]
linear.weight shape: (1, 3)
[[1. 1. 1.]]
linear.bias shape: (1,)
[-0.00999938]
Prediction completed.
predictions: 

[0.9512004  0.95166236 0.9512004 ]
```
当然，mini 版本数据是为了能够理解数据的格式，快速跑通程序，用同样的代码跑完整数据，其结果和 loss 才会有效。

最后我们把结果存储到 `csv` 文件中。
```
test['click'] = predictions
test[['id', 'click']].to_csv('data/result.csv', index=False)
print("Results saved to result.csv")
```




## 5.4 完整代码实现
完整的优化过的可执行代码如下：
```
import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from sklearn.preprocessing import OrdinalEncoder

def print_model_params_torch(model):
    """Print weights and biases of each layer in the PyTorch model."""
    print("Model parameters: ")
    for name, param in model.named_parameters():
        print(f"{name} shape: {tuple(param.shape)}")
        print(param.data.cpu().numpy())

class EmbeddingLR(nn.Module):
    def __init__(self, field_dims):
        """
        Logistic Regression implemented with Embedding lookups.
        Each categorical field uses an embedding of dimension 1.
        """
        super().__init__()
        self.embeddings = nn.ModuleDict({
            field: nn.Embedding(num_embeddings, 1) for field, num_embeddings in field_dims.items()
        })
        # Initialize all embedding weights to 1.0
        with torch.no_grad():
            for _, emb in self.embeddings.items():
                emb.weight.fill_(1.0)
        # Input dimension for LR is the number of features
        input_dim = len(field_dims)
        self.linear = nn.Linear(input_dim, 1, bias=True)
        # Initialize linear layer weights and bias
        with torch.no_grad():
            self.linear.weight.fill_(1.0)
            self.linear.bias.fill_(0.0)  # Initialize bias to 0
        self.linear.weight.requires_grad = False  # Do not train linear layer weights

    def forward(self, x):
        emb_list = []
        for field in self.embeddings:
            emb = self.embeddings[field](x[field])  # [batch_size, 1]
            emb_list.append(emb)
        x_emb = torch.cat(emb_list, dim=1)  # [batch_size, num_fields]
        logits = self.linear(x_emb).squeeze(1)
        prob = torch.sigmoid(logits)
        return prob

def preprocess_data_with_ordinal_encoder(train_df, test_df, cat_features):
    """
    Encode categorical features using OrdinalEncoder.
    Unknown categories in test set are assigned to a special OOV index.
    field_dims: dict mapping feature name to number of unique values (+1 for OOV).
    """
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1)
    train_df[cat_features] = encoder.fit_transform(
        train_df[cat_features].astype(str))
    test_df[cat_features] = encoder.transform(
        test_df[cat_features].astype(str))
    # +1 for 0-indexing, +1 for OOV
    field_dims = {feat: int(train_df[feat].max()) + 2 for feat in cat_features}
    # Replace unknown values in test set with OOV index
    for feat in cat_features:
        test_df[feat] = test_df[feat].replace(-1, field_dims[feat] - 1)
    return train_df, test_df, field_dims

def embedding_lr_train_predict(
    x_train: pd.DataFrame, y_train: np.ndarray, x_test: pd.DataFrame, field_dims,
    emb_dim=1, epochs=1, batch_size=64, lr=0.001
) -> np.ndarray:
    """
    Train EmbeddingLR model and predict on test data.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EmbeddingLR(field_dims).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    y_train_tensor = torch.FloatTensor(y_train).to(device)
    train_tensor = {field: torch.LongTensor(
        x_train[field].values).to(device) for field in field_dims}
    test_tensor = {field: torch.LongTensor(
        x_test[field].values).to(device) for field in field_dims}
    n_samples = len(x_train)
    for epoch in range(epochs):
        permutation = torch.randperm(n_samples)
        for i in range(0, n_samples, batch_size):
            indices = permutation[i:i+batch_size]
            batch_x = {field: val[indices]
                       for field, val in train_tensor.items()}
            batch_y = y_train_tensor[indices]
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
        model.train()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")

    print("Predicting on test data...")
    print_model_params_torch(model)
    with torch.no_grad():
        pred = model(test_tensor).cpu().numpy().flatten()
        print("Prediction completed.")
    return pred

def main():
    # Data preparation
    dtype_map = {
        'id': str,
        'device_id': 'category',
        'site_id': 'category',
        'app_id': 'category',
        'click': 'int8',
    }

    train = pd.read_csv(
        "data/train_mini.csv",
        dtype=dtype_map,
        usecols=['device_id', 'site_id', 'app_id', 'click']
    )

    test = pd.read_csv(
        "data/test_mini.csv",
        dtype=dtype_map,
        usecols=['id', 'device_id', 'site_id', 'app_id']
    )

    cat_features = ['device_id', 'site_id', 'app_id']

    x_train = train[cat_features].copy()
    x_test = test[cat_features].copy()
    y_train = train['click'].values
    x_train, x_test, field_dims = preprocess_data_with_ordinal_encoder(
        x_train, x_test, cat_features)

    print("Train sample:")
    print(x_train.sample(3))
    print("Test sample:")
    print(x_test.sample(3))
    print("field_dims : ", field_dims)
    print("Label sample: ")
    print(y_train[:3])

    predictions = embedding_lr_train_predict(
        x_train, y_train, x_test, field_dims,
        emb_dim=1, epochs=10, batch_size=1024, lr=0.001
    )
    print('predictions: \n')
    print(predictions)
    test['click'] = predictions
    test[['id', 'click']].to_csv('data/result.csv', index=False)
    print("Results saved to result.csv")

if __name__ == "__main__":
    main()
```
把训练和测试文件名从 `train_mini.csv test_mini.csv` 改成 `trian.csv test.csv`，用完整的 Kaggle 数据集输出：
```
Train sample:
          device_id  site_id  app_id
1154616   2049923.0   2474.0  7884.0
31887264  1780272.0   1748.0  7884.0
11387540  1780272.0   1461.0  7884.0
Test sample:
         device_id  site_id  app_id
549663   2686408.0   2494.0    35.0
1057028  1780272.0    527.0  7884.0
3388318  1780272.0   2494.0  5187.0
field_dims :  {'device_id': 2686409, 'site_id': 4738, 'app_id': 8553}
Label sample: 
[0 0 0]
Epoch 1/10, Loss: 0.361843
Epoch 2/10, Loss: 0.418580
Epoch 3/10, Loss: 0.378626
Epoch 4/10, Loss: 0.366787
Epoch 5/10, Loss: 0.446000
Epoch 6/10, Loss: 0.382821
Epoch 7/10, Loss: 0.366201
Epoch 8/10, Loss: 0.347198
Epoch 9/10, Loss: 0.398940
Epoch 10/10, Loss: 0.399977
Predicting on test data...
Model parameters: 
embeddings.device_id.weight shape: (2686409, 1)
[[ 0.6827021 ]
 [ 0.6829472 ]
 [ 0.6828397 ]
 ...
 [-0.20825121]
 [ 0.68316865]
 [ 1.        ]]
embeddings.site_id.weight shape: (4738, 1)
[[ 1.6128718]
 [-1.978688 ]
 [-2.286401 ]
 ...
 [-2.2061126]
 [-1.9214967]
 [ 1.       ]]
embeddings.app_id.weight shape: (8553, 1)
[[-5.7423744]
 [ 0.3658319]
 [-2.3825526]
 ...
 [ 1.3174111]
 [-2.7539606]
 [ 1.       ]]
linear.weight shape: (1, 3)
[[1. 1. 1.]]
linear.bias shape: (1,)
[-1.0978541]
Prediction completed.
predictions: 

[0.12834524 0.2012678  0.2012678  ... 0.46294737 0.01973939 0.53890914]
Results saved to result.csv
```
大概训练了半小时的时间（CPU：M2Pro，内存占用不到 3G）。

文件写入到了 `data/result.csv` 文件中，大小为 143MB。

提交到 kaggle 评分看看：
<img width="1262" height="146" alt="截屏2025-08-03 12 53 00" src="https://github.com/user-attachments/assets/aa9a0662-9fee-49d3-b817-c1415b026c43" />

Loss 得分是 0.47，也不错了，这是只用了 3 个特征的逻辑回归拿到的结果，大家可以尝试下训练线性层的 3 个参数后会有多少提升，以及增加更多的特征。
