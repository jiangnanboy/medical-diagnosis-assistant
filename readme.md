# 🏥 智能医疗诊断助手

一个基于 LangGraph 和 DeepSeek 大模型构建的智能医疗诊断辅助系统。该项目模拟了完整的医疗诊断流程，从初步评估到最终报告生成，为医生和患者提供初步的诊断参考和治疗建议。

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-0.1+-green.svg)](https://python.langchain.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<img src="1.png" />

<img src="2.png" />

<img src="3.png" />

## ✨ 特性

- 🤖 **智能诊断流程**: 基于 LangGraph 构建的多步骤、状态驱动的诊断工作流。
- 🌏 **全中文界面**: 所有用户界面元素和输出均为中文，符合国内用户使用习惯。
- ⚡ **流式输出体验**: 实时显示诊断进度，无需等待整个流程完成，提升用户体验。
- 📊 **动态症状录入**: 支持动态添加和删除多个症状，灵活记录患者情况。
- 🩺 **生命体征监测**: 集成血压、心率、体温等关键生命体征输入。
- 📋 **完整医疗报告**: 自动生成包含诊断、治疗和随访计划的详细医疗报告。
- 🔄 **医生审批模拟**: 内置模拟医生审批环节，确保诊断和治疗方案的严谨性。

## 🛠️ 技术栈

- **后端框架**: LangGraph (工作流编排)
- **AI 模型**: DeepSeek API
- **前端界面**: Streamlit
- **编程语言**: Python 3.8+

## 📋 先决条件

在运行此项目之前，请确保您已安装：

- Python 3.8 或更高版本
- 一个 DeepSeek API 密钥 (您可以在 [DeepSeek 官网](https://platform.deepseek.com/) 注册并获取)

## 🚀 安装与配置

### 1. 克隆仓库

```bash
git clone https://github.com/jiangnanboy/medical-diagnosis-assistant.git
cd medical-diagnosis-assistant
```

### 2. 创建虚拟环境

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. 安装依赖

运行以下命令安装依赖：

```bash
pip install -r requirements.txt
```

### 4. 配置环境变量

在项目根目录下创建一个名为 `.env` 的文件，并添加您的 DeepSeek API 密钥：

**.env**
```
DEEPSEEK_API="your_deepseek_api_key_here"
```

请将 `your_deepseek_api_key_here` 替换为您自己的 API 密钥。

## 🎯 使用方法

1.  **启动应用**:
    在激活虚拟环境后，运行以下命令：

    ```bash
    streamlit run app.py
    ```

2.  **打开浏览器**:
    应用启动后，它会自动在您的默认浏览器中打开 `http://localhost:8501`。

3.  **填写信息**:
    - 在左侧边栏填写患者的基本信息（姓名、年龄、病史等）。
    - 在主界面区域描述患者的症状（可动态添加多个症状）。
    - 输入患者的生命体征数据。

4.  **开始诊断**:
    点击 **"🔍 开始智能诊断"** 按钮，系统将开始执行诊断流程，并实时显示每个步骤的结果。

5.  **查看报告**:
    诊断完成后，您可以查看初步诊断、治疗方案、随访计划以及完整的医疗报告。

## 📁 项目结构

```
medical-diagnosis-assistant/
├── app.py                 # 主应用程序文件
├── .env                   # 环境变量配置文件 (需要自行创建)
├── requirements.txt       # 项目依赖列表 (需要自行创建)
└── README.md             # 项目说明文档
```

## 🔄 诊断流程图

以下是该智能诊断系统的核心工作流程图，展示了从输入到输出的完整决策路径：

```mermaid
graph TD
    A[开始智能诊断] --> B[输入患者信息]
    B --> C[输入症状描述]
    C --> D[输入生命体征]
    D --> E[初步评估和分诊]
    
    E --> F{评估紧急程度}
    F -->|紧急| G[启动紧急检查流程]
    F -->|高| H[启动优先检查流程]
    F -->|中/低| I[启动常规检查流程]
    F -->|无检查需求| J[直接进入诊断阶段]
    
    G --> K[开具检查单]
    H --> K
    I --> K
    J --> L[诊断分析]
    
    K --> M[模拟检查结果]
    M --> L
    
    L --> N{是否需要会诊}
    N -->|是| O[医生审批]
    N -->|否| P[制定治疗方案]
    
    O --> Q{审批结果}
    Q -->|批准| P
    Q -->|不批准| R[返回修改]
    R --> L
    
    P --> S[医生审批治疗方案]
    S --> T{审批结果}
    T -->|批准| U[制定随访计划]
    T -->|不批准| V[修改治疗方案]
    V --> P
    
    U --> W[生成最终报告]
    W --> X[显示诊断结果]
    X --> Y[结束]
    
    %% 错误处理路径
    E --> Z{评估失败}
    Z -->|是| AA[生成错误报告]
    Z -->|否| F
    
    K --> BB{检查失败}
    BB -->|是| AA
    BB -->|否| M
    
    L --> CC{诊断失败}
    CC -->|是| AA
    CC -->|否| N
    
    P --> DD{治疗制定失败}
    DD -->|是| AA
    DD -->|否| S
    
    U --> EE{随访计划失败}
    EE -->|是| AA
    EE -->|否| W
    
    W --> FF{报告生成失败}
    FF -->|是| AA
    FF -->|否| X
    
    AA --> X
    
    %% 样式定义
    classDef startEnd fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    classDef process fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
    classDef decision fill:#fff3e0,stroke:#e65100,stroke-width:2px
    classDef error fill:#ffebee,stroke:#b71c1c,stroke-width:2px
    
    class A,Y startEnd
    class B,C,D,E,G,H,I,J,K,M,L,P,S,U,W,X process
    class F,N,Q,T decision
    class Z,BB,CC,DD,EE,FF,AA error
```
流程图说明 
1. 输入阶段 

     患者信息录入：姓名、年龄、性别、既往病史、过敏史、当前用药
     症状描述：症状名称、持续时间、严重程度、详情/位置/诱因
     生命体征：血压、心率、体温、呼吸频率、血氧饱和度

2. 初步评估阶段 

     系统根据患者信息、症状和生命体征进行紧急程度评估
     评估结果分为：紧急、高、中、低四个等级
     根据紧急程度决定后续检查策略

3. 检查阶段 

     紧急情况：直接进入紧急检查流程
     高优先级：启动优先检查流程
     常规情况：启动常规检查流程
     无检查需求：直接进入诊断阶段

4. 诊断阶段 

     综合分析患者信息、症状、生命体征和检查结果
     生成主要诊断和鉴别诊断
     评估是否需要专科会诊

5. 治疗方案阶段 

     根据诊断结果制定个性化治疗方案
     包括药物治疗、非药物治疗、生活方式建议等
     提交医生审批 

6. 审批阶段 

     模拟医生审批流程
     审批不通过则返回相应阶段进行修改
     审批通过则进入下一阶段

7. 随访计划阶段 

     制定详细的随访时间表
     确定需要观察的症状和指标
     设置紧急情况处理方案

8. 报告生成阶段 

     生成完整的医疗报告
     包含所有诊断信息和治疗建议
     提供可下载的文档格式

9. 错误处理 

      每个阶段都有错误检测机制
      出现错误时生成错误报告
      确保用户了解问题所在

数据流向： 患者信息 → 症状 → 生命体征 → 初步评估 → 检查策略 → 检查结果 → 诊断分析 → 治疗方案 → 医生审批 → 随访计划 → 最终报告

关键决策点 

     紧急程度评估：决定检查优先级
     会诊需求判断：是否需要专科医生参与
     医生审批：确保诊断和治疗方案的安全性
     错误处理：保证流程的健壮性

这个流程图展示了整个智能医疗诊断程序的完整工作流程，包括所有可能的路径和决策点，帮助理解系统的工作机制。 

## 📄 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

---

## ⚠️ 免责声明

**本项目仅供学习和研究目的，不能替代专业医疗人员的诊断和建议。**

- 所有生成的诊断结果、治疗方案和报告均为 AI 模型模拟生成，仅供参考。
- 请勿将本系统的输出作为唯一的医疗决策依据。
- 如有任何健康问题，请务必咨询执业医师或前往正规医疗机构就诊。
- 开发者不对因使用本系统而产生的任何后果承担责任。
- 




