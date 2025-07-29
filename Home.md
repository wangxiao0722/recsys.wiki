Welcome to the recsys wiki!

> 比赛链接 https://www.kaggle.com/c/avazu-ctr-prediction/data

这是一个典型的点击率预测（Click-Through Rate, CTR）任务，数据结构和字段设计也比较常见。
- 目标：预测广告是否被点击（click=1），即构建一个二分类模型，输出每条广告展示的点击概率。
- 训练集：10 天的点击数据，包含点击和未点击样本，但非点击样本经过了采样（subsample），需要注意样本不均衡问题。
- 测试集：第 11 天的广告展示数据，用来预测点击概率。
- 评价指标：Kaggle CTR 任务通常用 AUC（Area Under ROC Curve）或 logloss，本题目采用 logloss 评估。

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