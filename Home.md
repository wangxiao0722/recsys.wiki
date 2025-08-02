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