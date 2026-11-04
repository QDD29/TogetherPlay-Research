# 二进制上传通路测试（非完整分卷）

2026-11-04：在当前 ChatGPT 会话中，已把原始分类归档
`TogetherPlay_01_Raw_Steam_and_Provenance.zip` 的**前192字节**
通过GitHub连接器的Base64 Git Blob API成功上传，并提交在本目录。

- 文件：`TogetherPlay_01_first_192_bytes.bin`
- 字节数：192
- Git Blob SHA-1：`234806f9bdecfb165f36efb66ef3c075e4d2c271`
- 文件前192字节 SHA256：`9ae37913dd0c2e48eba05e3ad4324a99521e139c84fca52a20d3adbf75e4c359`
- 原始完整归档字节数：177249912
- 原始完整归档 SHA256：`842725f10019da6d70fa7cccb14ea1935b96626f3fe0a41ad469f2e2c3caa5ae`

这一测试只证明：连接器可以接收**已经作为Base64字符串传入的少量实际二进制字节**。
它**不证明**能直接读取ChatGPT运行容器中的文件，也不证明能自动批量传输约679MB归档。
192字节不是有效ZIP、不能解压，也不可用来恢复完整研究数据。

目前仍需要能够从运行容器批量向GitHub发送文件字节的连接，或者能访问原始文件的受信任传输代理。不得把测试文件误认为完整上传。


## 完整可打开的小型ZIP实测

已额外通过同一Base64 Git Blob接口提交 `dense_data_audit_mini.zip`，共323字节；
它完整封装了历史密集数据实验的 `data_audit.json`，是一个真实的、可解压的ZIP。

- Git Blob SHA-1：`1ef585d3b224f16b13264b10d30827a947131e57`
- ZIP SHA256：`651f03ad1b27833b61d0f1cbd6f37692b7fd6a2108741fd5c361b2cfdc4e6837`

**状态：小型二进制上传成功；约679MB原始分类包没有自动传输成功。**
缺失的是从模型运行容器批量把文件字节送入GitHub连接器的桥接能力，
不是Git Blob接口不支持二进制，也不是用户私有仓库权限不足。
