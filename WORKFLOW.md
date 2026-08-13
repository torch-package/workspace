# 工作流程

## 数据合成

数据合成需要STATIC_HOME的写入权限， DYNAMIC_HOME的读取/写入权限。

1. 提交任务在线生成wmt19.transaltions()，这个的预期速度应该是几十个样本每秒
2. 提交任务在线生成wmt19.transaltions()的过滤视角
3. 提交任务在线生成wmt19.transaltions().synthesize()，这个预期速度应该是四五个样本每秒
4. 提交任务在线生成wmt19.transaltions().synthesize()的过滤视角
5. 提交任务在线生成wmt19.transaltions().synthesize()的过滤视角的tokenizer view, 至少包括longcat \ bicodec \ glm4。

## 下游任务

下游任务只要STATIC_HOME的读取权限， DYNAMIC_HOME的读取/写入权限。

1. workspace维护所有需要的环境描述以及按依赖闭包隔离的安装/验证脚本，唯一入口是
   [`environments/environments.toml`](environments/environments.toml) 和对应的
   `environments/profiles/<profile>/install.sh`。
2. 下游任务只需要通过指定的 profile 和已安装环境来 source `env.sh` 后就可以访问所有逻辑资产，
   下游任务只需要只读权限；job wrapper 不安装依赖。

## 备注

1. 中间需要的模型权重来源唯一，无论环境，并且可以自动下载到DYNAMIC_HOME下，根据实际来源放在HF_HOME或者TORCH_HOME。。
