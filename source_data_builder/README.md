# 从原始Steam CSV重建密集好友数据

从此目录查找源数据整理、构建与核验入口。

本目录保存02号附件中原有的数据构造程序、配置、依赖及来源说明，**11份原文件逐字节复制，7份Python源码全部通过语法解析**。对应路径与SHA256见`source_provenance.json`。`README_zh.md`是原数据包的历史说明，原样保留；本文件说明当前源码子包的使用方法。

本目录没有重复存入大体积数据。新实验工程的`data/`已经包含本次训练需要的密集数据，可以独立训练与回放。从原始来源重新执行用户筛选、好友图构造、时长聚合和候选生成，则仍需用户已有01号包中的`Steam好友行为数据.zip`。

## 本次实际做过什么

- 已恢复并读取原始数据和密集数据。
- 已重新扫描全部原始拥有/时长及好友文件，对所选`dense_capped2000`的2,932,131条拥有及两种时长、59,199条好友、4,795,762条候选进行全量认证。
- 已对原数据包发布清单的49个文件项进行SHA256核验。
- 已将本目录全部11份原构造文件与源文件进行逐字节SHA256对账。
- 已实际运行`python source_data_builder/run.py --help`检查命令入口，并解析全部7份Python源码。

**本次没有重新执行原构造器的完整`rebuild`链路。** 数据恢复审计通过不等于本次重新从79,314个原用户运行了一遍所有三档core筛选。当前证据见`../audit/data_restore.json`和`../reports/ATTACHMENT_DATA_AUDIT_zh.md`。

## 1. 输入格式

01号附件外层是`TogetherPlay_01_Raw_Steam_and_Provenance.zip`，其中真正的原始压缩包路径是：

```text
TogetherPlay_Delivery_2026-11-03/
  01_原始数据与来源/
    Steam好友行为数据.zip
```

内层ZIP必须包含：

```text
hf/README.md
hf/0/{users.csv,games.csv,friends.csv,users_games.csv}
hf/20000/{users.csv,games.csv,friends.csv,users_games.csv}
hf/39935/{users.csv,games.csv,friends.csv,users_games.csv}
hf/59526/{users.csv,games.csv,friends.csv,users_games.csv}
```

原始数据归档的SHA256为：

```text
10d6e40c124ccaf41f2dd38a1b7093a41a61b78b4e97a825f4d6c092f5130256
```

构造器直接流式读取内层ZIP中的CSV，不要求先把637 MB的原始CSV再次展开到磁盘。不能把01号外层ZIP直接传给`--archive`。

## 2. 依赖

原构造依赖已原样保留在`requirements.txt`：NumPy 2.3.5、Pandas 2.2.3、SciPy 1.17.0、NetworkX 3.6.1。原记录中的构造环境是Python 3.13.5、CPU。该链路不使用PyTorch或GPU。

建议在单独的数据构造环境安装原依赖；不需要更改新实验工程已安装的训练环境：

```bash
python -m venv .venv-data
# Linux/macOS激活：source .venv-data/bin/activate
# Windows PowerShell激活：.venv-data\Scripts\Activate.ps1
python -m pip install -r source_data_builder/requirements.txt
```

以上安装命令是本地复现步骤。本次没有在新的虚拟环境重装这一套旧版本后执行完整原始构造，因此不把该环境描述为本次重新认证过的构造环境。

## 3. 从01号包重建

以下命令从新工程根目录运行。将示例路径替换为实际路径，目标目录必须尚不存在：

```bash
python -m zipfile -e /path/to/TogetherPlay_01_Raw_Steam_and_Provenance.zip /path/to/raw_input

python source_data_builder/run.py rebuild \
  --archive "/path/to/raw_input/TogetherPlay_Delivery_2026-11-03/01_原始数据与来源/Steam好友行为数据.zip" \
  --dest /path/to/dense_rebuilt
```

脚本按顺序调用：

1. `src/prepare_source.py`：统一源用户/游戏身份，读取去重拥有及正时长关系，核对好友来源，生成共享多人游戏计数。
2. `src/profile_bounded_cores.py`：在不同游戏库上限下计算满足最低共同游戏数的社交core。
3. `src/build_dataset.py`：选择用户与全部内部合格好友，按字段最大值聚合时长，构造三个数据版本、个人正例划分、好友对划分、共同游戏候选和诊断市场。
4. `src/verify_dataset.py`：核验三档结构、全部候选交集和好友来源；此原验证器的源时长核对仍是固定1,000条抽样。
5. `src/write_readme.py`：从输出审计结果生成说明。

`configs/build.json`固定原始发布参数：至少10款正时长游戏、至少5款共同多人代理游戏、最低内部合格好友度数10、好友划分最小度数4/2/2，种子20261103。修改门槛后，原验证器中的发布契约也需要一致修改，不能沿用原规模结论。

生成目录包含`data/dense_full`、`data/dense_capped2000`、`data/dense_capped1000`及公共游戏目录，并保留`work_cache/`中的中间缓存。历史说明生成器中的固定日期和Python版本属于原代码模板，新的实际执行环境与时间应另行记录。

重建后可以运行：

```bash
python /path/to/dense_rebuilt/run.py demo --view dense_capped2000
python /path/to/dense_rebuilt/run.py verify --archive /path/to/Steam_source.zip
```

其中第二条的`Steam_source.zip`必须指向实际使用的内层原始ZIP。这个源码子包本身没有`data/`，因此不要在`source_data_builder/`目录直接执行`demo`或`verify`；先`rebuild`，再对生成目录运行这些命令。

## 4. 如果手中只有已经解压的hf目录

保持上述17个文件及`hf/`前缀，在包含`hf`目录的父目录运行Python标准库重新打包：

```bash
python -m zipfile -c /path/to/Steam_source_repacked.zip hf
```

再把该压缩包传给`rebuild --archive`。重新打包的ZIP字节级SHA256会不同于原ZIP，构造器会记录新归档的实际哈希；文件内容和目录完整性需要单独对账。不能把重打包ZIP或新生成的压缩数据文件声称为旧归档的逐字节副本。

## 5. 来源与许可保留

`docs/SOURCE_README.md`保留了数据来源、匿名化说明及上游项目链接，并声明数据使用GNU GPL v3.0。`GPL-3.0.txt`随附标准许可正文；`LICENSE_NOTICE.txt`说明其来源与范围。本次复制不改变原始来源声明，也不对历史构造程序另行虚构作者或许可授权。

源代码恢复与数据认证均有实际文件证据。完整原始构造的重新运行结果，需要在真正执行上述`rebuild`命令之后再判断。
