# Love Prediction

一个基于 Spring Boot 的恋爱/表白成功概率预测网站。用户可以输入双方基本信息、互动评分、偏好权重和兴趣相似性，系统会结合 Speed Dating 数据集风格的关键特征，通过逻辑回归模型输出预测概率，并记录查询关系用于判断“互相喜欢”。

## 功能特性

- 输入双方姓名、年龄、文化背景等基础信息。
- 输入吸引力、真诚度、聪明程度、幽默感、上进心、共同兴趣等评分。
- 输入用户对各项品质的偏好权重。
- 根据评分和权重计算加权综合评分。
- 使用逻辑回归模型生成稳定且连续变化的预测概率。
- 使用数据库保存查询记录，支持反向查询时提示“匹配成功”。
- 提供热门查询对象统计接口。
- 支持本地开发和微信云托管部署两套 profile。

## 技术栈

- Java 8
- Spring Boot 2.7.14
- Spring Web
- Spring Data JPA
- MySQL
- Docker
- 微信云托管 / Tencent CloudBase Run

## 项目结构

```text
src/main/java/com/example/love_prediction
├── controller      # REST API 和 Web 入口
├── dao             # JPA Entity 与 Repository
├── dto             # 数据传输对象
├── service         # 业务逻辑与预测逻辑
├── converter       # Entity/DTO 转换
└── util            # 加密、微信消息工具

src/main/resources
├── static/index.html              # 前端页面
├── application.properties         # 通用配置
├── application-local.properties   # 本地开发配置
└── application-cloud.properties   # 云端部署配置
```

## 预测逻辑

系统预测分为两层：

1. 互选匹配判断  
   当用户 A 查询用户 B 时，系统会先检查数据库中是否存在 `B -> A` 的历史记录。如果存在，则认为双方互相查询/喜欢，直接返回匹配成功提示。

2. 逻辑回归概率预测  
   如果没有反向记录，系统会把输入转换为 18 个模型特征，然后使用逻辑回归参数计算匹配概率。模型参数由 `tools/train_speed_dating_model.py` 从 `speeddating.csv` 清洗、训练、评估后导出。

主要特征包括：

- `age_gap`：双方年龄差
- `samerace`：文化背景是否相近
- `attractive_o`：吸引力评分
- `sincere_o`：真诚度评分
- `intelligence_o`：聪明程度评分
- `funny_o`：幽默感评分
- `ambition_o`：上进心评分
- `shared_interests_o`：共同兴趣评分
- `interests_correlate`：兴趣相似性
- `like`：互动氛围 / 整体相处感觉
- `guess_prob_liked`：用户判断对方喜欢自己的可能性
- `weighted_rating`：按偏好权重计算的综合评分

说明：模型训练和在线预测是两个独立步骤。训练脚本负责读取 `speeddating.csv`、清洗数据、训练模型并导出参数；Spring Boot 后端在用户请求到来时直接使用已导出的逻辑回归参数计算概率，不会在每次请求时重新训练模型。

## 数据处理与模型训练

项目提供训练脚本：

```text
tools/train_speed_dating_model.py
```

该脚本用于完成数据处理与模型训练流程：

1. 读取 `speeddating.csv`。
2. 清洗 `b'0'`、`b'female'` 等字节字符串格式。
3. 将年龄、评分、偏好权重、兴趣相似性等字段转换为数值。
4. 构造 `age_gap`、`weighted_rating` 等模型特征。
5. 使用中位数填补缺失值。
6. 划分训练集与测试集。
7. 支持训练 `DecisionTreeClassifier` 决策树或 `LogisticRegression` 逻辑回归模型。
8. 输出 Accuracy、Precision、Recall、F1、AUC 等评估指标。
9. 导出 Java 后端使用的模型参数。

在项目根目录运行：

```powershell
python tools/train_speed_dating_model.py --csv "../speeddating.csv" --out "D:/Desktop/大数据/logistic_with_like_model" --class-weight none --model logistic
```

脚本会生成：

```text
speed_dating_training_report.md
speed_dating_missing_rates.csv
speed_dating_feature_importance.csv
logistic_regression_java_params.txt
```

如果本机默认 Python 没有安装 `scikit-learn`，可使用 Anaconda Python 运行脚本。

后端在线预测使用导出的逻辑回归参数。`like` 字段在页面中解释为“互动氛围/整体相处感觉”，用于表示双方相处体验，而不是单方面“我有多喜欢对方”。

## 环境变量

项目不会在仓库中保存真实数据库账号密码。运行前需要配置以下环境变量：

```text
DB_URL=jdbc:mysql://localhost:3306/springboot_demo?useSSL=false&serverTimezone=Asia/Shanghai&characterEncoding=utf-8
DB_USERNAME=your_mysql_username
DB_PASSWORD=your_mysql_password
LOVE_ENCRYPTION_KEY=your_key
```

`LOVE_ENCRYPTION_KEY` 需要是 16 字节字符串，用于 AES 加密姓名字段。

可以参考 [.env.example](./.env.example)。

## 本地运行

确保本地已经准备好 MySQL 数据库，并设置环境变量。

PowerShell 示例：

```powershell
$env:DB_URL="jdbc:mysql://localhost:3306/springboot_demo?useSSL=false&serverTimezone=Asia/Shanghai&characterEncoding=utf-8"
$env:DB_USERNAME="your_mysql_username"
$env:DB_PASSWORD="your_mysql_password"
$env:LOVE_ENCRYPTION_KEY="loveconsult-2026"
.\mvnw.cmd spring-boot:run "-Dspring-boot.run.profiles=local"
```

启动后访问：

```text
http://localhost:8080
```

接口测试：

```powershell
Invoke-RestMethod -Uri "http://localhost:8080/api/popular"
```

## 云端部署

项目包含 Dockerfile，可用于微信云托管部署。

云端默认 profile 为 `cloud`，数据库连接信息建议在云托管环境变量中配置：

```text
DB_URL=jdbc:mysql://your-cloud-db-host:3306/springboot_demo?useSSL=false&serverTimezone=Asia/Shanghai&characterEncoding=utf-8
DB_USERNAME=your_cloud_db_username
DB_PASSWORD=your_cloud_db_password
LOVE_ENCRYPTION_KEY=your_16_byte_key
```

构建方式：

```bash
docker build -t love-prediction .
```

容器端口：

```text
8080
```

## 常用接口

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/api/love` | 提交双方信息并返回预测结果 |
| `GET` | `/api/popular` | 查询当前最热门的被查询对象 |
| `GET` | `/love_record/{id}` | 根据 ID 查询记录 |
| `POST` | `/love_record` | 新增记录 |
| `DELETE` | `/love_record/{id}` | 删除记录 |

## 后续优化方向

- 增加更多接口测试和前端表单校验。
- 将模型参数从 Java 常量改为配置文件或 JSON 文件加载，方便后续迭代。
- 增加模型版本号和训练日期记录。
- 修复历史文件中的中文乱码。
- 使用环境变量或密钥管理服务托管所有敏感配置。
