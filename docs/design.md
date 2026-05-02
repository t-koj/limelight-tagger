# LimeLight Tagger 設計書

## 1. 概要

LimeLight Tagger は、画像ファイルに対して機械学習モデル (WD EVA02-large-tagger-v3) を用いてタグを推論し、タグをキャプションファイルに保存するコマンドラインツールである。

## 2. システムアーキテクチャ

### 2.1 全体構成 (レイヤー図)

```mermaid
graph TB
    subgraph CLI["CLI Layer (cli.py)"]
        CLI_LOGIC["引数解析 → パイプライン管理 → 進捗表示"]
    end
    
    subgraph APP["Application Logic Layer"]
        SCANNER["Scanner<br/>(画像検索)"]
        TAGGER_APP["Tagger<br/>(推論)"]
        CAPTION["Caption Writer<br/>(出力)"]
    end
    
    subgraph MODEL["Model Layer"]
        MODEL_MGR["ModelManager<br/>(DL・キャッシュ)"]
        TAGGER_MODEL["ImageTagger<br/>(推論エンジン・GPU)"]
    end
    
    subgraph INFRA["Infrastructure Layer"]
        PYTORCH["PyTorch"]
        HF["HF Hub"]
        OS_DIR["OS Directory"]
        FILE_IO["File I/O"]
    end
    
    CLI --> APP
    APP --> MODEL
    MODEL --> INFRA
```

### 2.2 モジュール構成と依存関係

```mermaid
graph LR
    subgraph package["limelight_tagger"]
        CLI["cli.py<br/>CLI"]
        CONFIG["config.py<br/>Constants"]
        SCANNER["scanner.py<br/>Scanner"]
        CAPTION["caption.py<br/>CaptionWriter"]
        
        subgraph model_pkg["model"]
            MANAGER["manager.py<br/>ModelManager"]
            TAGGER["tagger.py<br/>ImageTagger"]
        end
    end
    
    PYTORCH["torch<br/>timm"]
    HF_HUB["huggingface_hub"]
    PLATFORMDIRS["platformdirs"]
    PIL["Pillow"]
    TQDM["tqdm"]
    
    CLI --> CONFIG
    CLI --> SCANNER
    CLI --> CAPTION
    CLI --> MANAGER
    CLI --> TAGGER
    
    SCANNER --> CONFIG
    CAPTION --> CONFIG
    MANAGER --> CONFIG
    MANAGER --> HF_HUB
    MANAGER --> PLATFORMDIRS
    
    TAGGER --> CONFIG
    TAGGER --> PYTORCH
    TAGGER --> PIL
    
    style CLI fill:#e1f5ff
    style MANAGER fill:#fff9c4
    style TAGGER fill:#fff9c4
    style SCANNER fill:#f0f4c3
    style CAPTION fill:#f0f4c3
```

### 2.3 クラス図

```mermaid
classDiagram
    class ModelManager {
        -data_dir: Path
        +__init__()
        +ensure_model_loaded() void
        +get_model_path() Path
        +get_tags_path() Path
        -_download_model() void
        -_verify_cache() bool
    }
    
    class ImageTagger {
        -model: torch.nn.Module
        -tags: list[str]
        -device: str
        +__init__(model_path: Path, tags_path: Path, device: str)
        +tag_image(image_path: Path) list[str]
        +tag_images(image_paths: list[Path]) list[list[str]]
        -_preprocess_image(image: Image) torch.Tensor
        -_inference(images: torch.Tensor) torch.Tensor
        -_filter_tags(scores: torch.Tensor) list[str]
    }
    
    class CLI {
        +main(argv: list[str]) int
        -_parse_args(argv: list[str]) Namespace
        -_validate_input(args: Namespace) None
        -_run_pipeline(args: Namespace) None
        -_should_show_progress(image_count: int) bool
    }
    
    class Scanner {
        +scan_images(root_dir: Path) Iterator[Path]
        -_is_image(path: Path) bool
    }
    
    class CaptionWriter {
        +write_caption(image_path: Path, tags: list[str], prefix: str, suffix: str, add_parent_name: bool) void
        -_generate_caption_path(image_path: Path, prefix: str, suffix: str) Path
        -_extract_parent_name(image_path: Path) str
    }
    
    CLI --> ModelManager
    CLI --> ImageTagger
    CLI --> Scanner
    CLI --> CaptionWriter
```

## 3. 各モジュールの責務

### 3.1 cli.py (CLI インターフェース)

**責務**:
- コマンドライン引数の解析
- 入力値の検証
- 処理パイプラインの調整
- ユーザーへの進捗報告

**入力**:
```
limelight-tagger input_dir [--prefix PREFIX] [--suffix SUFFIX] [--add-parent-name]
```

**処理フロー**:
1. 引数解析・検証
2. ModelManager でモデル初期化
3. Scanner で画像を検索
4. 画像数が1以上の場合は進捗バーを表示
5. 各画像に対して: 推論 → キャプション出力
6. 完了報告

**エラーハンドリング**:
- 入力ディレクトリが存在しない → 終了コード1
- モデルダウンロード失敗 → 終了コード2
- キャプション出力権限なし → スキップして継続

### 3.2 config.py (定数・設定)

**定数定義**:
```python
MODEL_REPO_ID = "SmilingWolf/wd-eva02-large-tagger-v3"
MODEL_FILE = "model.safetensors"
TAGS_FILE = "selected_tags.csv"
TAG_CONFIDENCE_THRESHOLD = 0.35
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
IMAGE_SIZE = 448  # モデル入力サイズ
```

### 3.3 scanner.py (画像ファイル検索)

**責務**:
- 指定ディレクトリから画像ファイルを再帰的に検索
- 相対パス情報を保持して出力

**インターフェース**:
```python
def scan_images(root_dir: Path) -> Iterator[Path]:
    """
    root_dir 配下の全画像ファイルを返す。
    
    Args:
        root_dir: スキャン対象のルートディレクトリ
    
    Yields:
        画像ファイルの絶対パス (root_dir 配下)
    
    Notes:
        - サブディレクトリも再帰的に探索
        - 隠しファイルはスキップ
        - シンボリックリンクは無視
    """
```

**実装詳細**:
- `pathlib.Path.glob("**/*")` で再帰探索
- 拡張子を確認して画像のみフィルタ
- `Path.is_file()` で通常ファイルのみ

### 3.4 model/manager.py (モデル管理)

**責務**:
- HuggingFace からモデルをダウンロード
- OS標準のデータディレクトリにキャッシュ
- キャッシュ検証 (ファイル存在確認)

**インターフェース**:
```python
class ModelManager:
    """モデルのダウンロード・キャッシュを管理する"""
    
    def __init__(self):
        """初期化時にデータディレクトリを決定"""
    
    def ensure_model_loaded(self) -> None:
        """
        モデルファイルとタグファイルが存在することを保証する。
        存在しない場合はダウンロード。
        
        Raises:
            RuntimeError: ダウンロード失敗時
        """
    
    def get_model_path(self) -> Path:
        """model.safetensors のパスを返す"""
    
    def get_tags_path(self) -> Path:
        """selected_tags.csv のパスを返す"""
```

**データディレクトリ**:
- macOS: `~/Library/Application Support/limelight-tagger`
- Linux: `~/.local/share/limelight-tagger`
- Windows: `%APPDATA%\limelight-tagger`
- 実装: `platformdirs.user_data_dir("limelight-tagger")`

**ダウンロード戦略**:
- `huggingface_hub.hf_hub_download()` を使用
- タイムアウト: 300秒
- 失敗時は詳細なエラーメッセージを表示

### 3.5 model/tagger.py (推論エンジン)

**責務**:
- PyTorch モデルのロード
- 画像の前処理
- GPU/CPU での推論実行
- タグ確信度の計算と フィルタリング

**インターフェース**:
```python
class ImageTagger:
    """PyTorch を用いた画像タグ推論"""
    
    def __init__(self, model_path: Path, tags_path: Path, device: str | None = None):
        """
        Args:
            model_path: model.safetensors のパス
            tags_path: selected_tags.csv のパス
            device: "cuda", "cpu", または None (自動選択)
        """
    
    def tag_image(self, image_path: Path) -> list[str]:
        """
        単一画像にタグを付与する。
        
        Args:
            image_path: 画像ファイルのパス
        
        Returns:
            タグのリスト (確信度の降順、閾値以上のもののみ)
        
        Raises:
            FileNotFoundError: 画像ファイルが見つからない
            ValueError: 画像フォーマットが無効
        """
    
    def tag_images(self, image_paths: list[Path]) -> list[list[str]]:
        """
        複数画像をバッチで推論する (GPU効率化)。
        
        Args:
            image_paths: 画像ファイルパスのリスト
        
        Returns:
            各画像に対応するタグリストのリスト
        """
```

**推論処理フロー**:

```mermaid
graph LR
    INPUT["📥 入力画像<br/>image.jpg"]
    
    subgraph prep["前処理"]
        LOAD["🖼️ Pillow.open<br/>RGB正規化"]
        RESIZE["📐 448x448<br/>リサイズ"]
        NORM["🔄 ImageNet正規化<br/>mean=[0.485, 0.456, 0.406]<br/>std=[0.229, 0.224, 0.225]"]
        TENSOR["➡️ torch.float32<br/>テンソル化"]
    end
    
    subgraph inf["推論フェーズ"]
        NO_GRAD["🔒 torch.no_grad()"]
        EVAL["📊 model.eval()"]
        FWD["🚀 順伝播<br/>EVA02-large"]
        SCORES["📈 出力 8000-dim<br/>確信度ベクトル"]
    end
    
    subgraph post["後処理"]
        FILTER["🎯 フィルタ<br/>confidence >= 0.35"]
        SORT["⬇️ 降順ソート"]
        TAGS_OUT["🏷️ タグリスト"]
    end
    
    OUTPUT["📤 出力<br/>list[str]"]
    
    INPUT --> LOAD --> RESIZE --> NORM --> TENSOR
    TENSOR --> NO_GRAD --> EVAL --> FWD --> SCORES
    SCORES --> FILTER --> SORT --> TAGS_OUT
    TAGS_OUT --> OUTPUT
```

推論処理の各ステップ:

1. **画像読み込み**
   - Pillow で RGB に正規化
   - サイズ: 448x448 (EVA02 標準)

2. **前処理**
   - ImageNet 標準化: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
   - テンソル変換: `torch.float32`

3. **推論**
   - `torch.no_grad()` で勾配計算を無効化
   - `model.eval()` で評価モード
   - 出力: 8000次元の確信度ベクトル

4. **タグ抽出**
   - 確信度 >= 0.35 のタグを選択
   - 確信度の降順でソート

5. **デバイス選択**
   ```python
   if device is None:
       device = "cuda" if torch.cuda.is_available() else "cpu"
   ```

**エラーハンドリング**:
- 画像読み込み失敗: ValueError をスロー
- メモリ不足: RuntimeError をキャッチして CPU に切り替え (必要に応じて)
- モデルロード失敗: RuntimeError をスロー

### 3.6 caption.py (キャプション出力)

**責務**:
- タグをテキストファイルに保存
- prefix/suffix に基づいてファイル名を生成
- add_parent_name フラグ処理

**インターフェース**:
```python
def write_caption(
    image_path: Path,
    tags: list[str],
    prefix: str = ".tag/",
    suffix: str = ".txt",
    add_parent_name: bool = False,
) -> None:
    """
    タグをキャプションファイルに保存する。
    
    Args:
        image_path: 元の画像ファイルパス
        tags: タグのリスト
        prefix: 出力ファイル名のプリフィクス (デフォルト: ".tag/")
        suffix: 出力ファイル拡張子 (デフォルト: ".txt")
        add_parent_name: 親ディレクトリ名をタグに追加するか (デフォルト: False)
    
    Raises:
        PermissionError: ファイル書き込み権限なし
        OSError: ディレクトリ作成失敗
    """
```

**ファイル名生成ロジック**:

例1: 基本的な場合
```
入力: /path/to/images/type1/image.jpg
prefix=".tag/", suffix=".txt"
出力: /path/to/images/type1/.tag/image.txt
```

例2: カスタム prefix
```
入力: /path/to/images/type1/image.jpg
prefix="captions/", suffix=".txt"
出力: /path/to/images/type1/captions/image.txt
```

例3: add_parent_name フラグ
```
入力: /path/to/images/type1/image.jpg
add_parent_name=True
タグに "type1" を追加して出力
```

**出力フォーマット**:
- タグをカンマ区切りで1行に出力
- 末尾の改行なし
- 例: `tag1, tag2, tag3`

**エラー処理**:
- 親ディレクトリが存在しない場合は作成
- 既存ファイルは上書き (warn ログ)
- 権限エラーは呼び出し側に throw

## 4. データフロー

### 4.1 メイン処理シーケンス

```mermaid
sequenceDiagram
    actor User
    participant CLI
    participant ModelManager
    participant ImageTagger
    participant Scanner
    participant CaptionWriter
    
    User ->> CLI: limelight-tagger input_dir
    
    CLI ->> CLI: 引数解析・検証
    
    CLI ->> ModelManager: ensure_model_loaded()
    ModelManager ->> ModelManager: キャッシュ確認
    alt モデル未キャッシュ
        ModelManager ->> ModelManager: HuggingFace からDL
    end
    ModelManager -->> CLI: OK
    
    CLI ->> ImageTagger: __init__(model_path, tags_path)
    ImageTagger ->> ImageTagger: モデルロード、GPU判定
    ImageTagger -->> CLI: Ready
    
    CLI ->> Scanner: scan_images(input_dir)
    Scanner -->> CLI: Iterator[Path]
    
    CLI ->> CLI: 進捗バー初期化
    
    loop For each image_path
        CLI ->> ImageTagger: tag_image(image_path)
        ImageTagger ->> ImageTagger: 画像読み込み
        ImageTagger ->> ImageTagger: 前処理 (448x448)
        ImageTagger ->> ImageTagger: 推論 (GPU/CPU)
        ImageTagger ->> ImageTagger: タグフィルタリング (>0.35)
        ImageTagger -->> CLI: list[str] (tags)
        
        CLI ->> CaptionWriter: write_caption(...)
        CaptionWriter ->> CaptionWriter: ファイル名生成
        CaptionWriter ->> CaptionWriter: ディレクトリ作成
        CaptionWriter ->> CaptionWriter: ファイル出力
        CaptionWriter -->> CLI: OK
        
        CLI ->> CLI: 進捗バー更新
    end
    
    CLI ->> CLI: 完了報告 (処理時間、ファイル数)
    CLI -->> User: 0 (成功)
```

### 4.2 処理フロー図

```mermaid
graph TD
    START["🎬 開始<br/>limelight-tagger input_dir"]
    PARSE["📋 引数解析・検証"]
    VALIDATE["✓ 入力ディレクトリ確認"]
    
    subgraph init["初期化フェーズ"]
        LOAD_MODEL["🔽 ModelManager.ensure_model_loaded()"]
        DOWNLOAD["⬇️ モデルDL<br/>キャッシュ確認"]
        INIT_TAGGER["🤖 ImageTagger 初期化<br/>GPU/CPU判定"]
    end
    
    subgraph scan["スキャンフェーズ"]
        SCAN["🔍 Scanner.scan_images()"]
        SHOW_BAR["📈 進捗バー初期化<br/>常に表示"]
    end
    
    subgraph process["処理フェーズ"]
        LOOP["🔄 For each image"]
        TAG["🏷️ ImageTagger.tag_image()"]
        WRITE["💾 CaptionWriter.write_caption()"]
        UPDATE["📊 進捗更新"]
    end
    
    subgraph finalize["完了フェーズ"]
        REPORT["📢 完了報告<br/>処理時間・ファイル数"]
        EXIT["✅ 終了コード0"]
    end
    
    subgraph errors["エラーハンドリング"]
        ERR_INPUT["❌ 入力エラー → exit 1"]
        ERR_MODEL["❌ モデルエラー → exit 2"]
        ERR_IMAGE["⚠️ 画像エラー → スキップ"]
        ERR_PERM["⚠️ 権限エラー → スキップ"]
    end
    
    START --> PARSE --> VALIDATE
    VALIDATE --> init
    init --> SCAN
    SCAN --> SHOW_BAR
    SHOW_BAR --> process
    process --> finalize
    finalize --> EXIT
    
    VALIDATE -.->|失敗| ERR_INPUT
    LOAD_MODEL -.->|失敗| ERR_MODEL
    TAG -.->|失敗| ERR_IMAGE
    WRITE -.->|失敗| ERR_PERM
```

## 5. エラーハンドリング戦略

### 5.1 エラー分類と対応

| 種類 | 原因 | 対応 |
|------|------|------|
| **回復不可** | 入力ディレクトリ不存在 | 終了コード1、エラーメッセージ |
| | モデルDL失敗 | 終了コード2、詳細エラー |
| **スキップ可** | 画像読み込み失敗 | ログ出力、次画像へ |
| | キャプション出力失敗 | ログ出力、次画像へ |
| | GPU メモリ不足 | CPU フォールバック試行 |

### 5.2 エラーハンドリングフロー (状態遷移図)

```mermaid
stateDiagram-v2
    [*] --> ValidateInput
    
    ValidateInput --> InputOK: 有効な入力
    ValidateInput --> ErrorInput: ❌ ディレクトリ不存在
    
    ErrorInput --> FailFast1["終了コード 1"]
    FailFast1 --> [*]
    
    InputOK --> InitModel
    InitModel --> ModelCached: ✓ キャッシュ存在
    InitModel --> Downloading: 🔽 ダウンロード開始
    
    Downloading --> DownloadOK: ✓ 成功
    Downloading --> ErrorModel: ❌ DL失敗
    
    ErrorModel --> FailFast2["終止コード 2"]
    FailFast2 --> [*]
    
    ModelCached --> ReadyToProcess
    DownloadOK --> ReadyToProcess
    
    ReadyToProcess --> Processing
    
    Processing --> ProcessImage: 各画像を処理
    ProcessImage --> TagImage: 推論実行
    
    TagImage --> TagOK: ✓ タグ取得成功
    TagImage --> TagError: ⚠️ 画像読込失敗
    
    TagError --> LogWarn1["⚠️ ログ出力"]
    LogWarn1 --> NextImage["➡️ 次画像へ"]
    
    TagOK --> WriteCaption: キャプション出力
    WriteCaption --> WriteOK: ✓ 出力成功
    WriteCaption --> WriteError: ⚠️ 権限エラー
    
    WriteError --> LogWarn2["⚠️ ログ出力"]
    LogWarn2 --> NextImage
    
    NextImage --> Processing: 続行
    
    Processing --> AllProcessed: 全画像処理完了
    AllProcessed --> Report["📢 完了報告"]
    Report --> Success["終止コード 0"]
    Success --> [*]
```

### 5.2 具体的な処理

```python
# cli.py
try:
    # パイプライン実行
except ValueError as e:
    logger.error(f"入力エラー: {e}")
    sys.exit(1)
except RuntimeError as e:
    if "model" in str(e).lower():
        logger.error(f"モデル初期化失敗: {e}")
        sys.exit(2)
    raise

# tagger.py
try:
    image = Image.open(image_path).convert("RGB")
except Exception as e:
    logger.warning(f"画像読み込み失敗 {image_path}: {e}")
    raise FileNotFoundError(f"Cannot load image: {image_path}")

# caption.py
output_dir = output_path.parent
output_dir.mkdir(parents=True, exist_ok=True)  # ディレクトリ自動作成
```

## 6. パフォーマンス考慮

### 6.1 GPU 活用

- CUDA デバイス自動検出: `torch.cuda.is_available()`
- バッチ推論サポート: 複数画像を GPU メモリに乗せて推論
- メモリ管理: 推論後に中間テンソルをクリア

### 6.2 進捗表示

進捗バーは常に表示する。画像が1枚以上存在する場合、tqdm で進捗を表示：
```python
# 画像が存在する場合は必ず進捗バーを表示
if image_count > 0:
    for image_path in tqdm(image_paths, desc="Processing images"):
        # 推論と出力処理
        pass
```

### 6.3 メモリ効率

- 画像は逐次処理 (全てメモリに乗せない)
- モデルは単一インスタンス (共有)
- テンソルは処理後に削除

## 7. 設定と定数

| 定数 | 値 | 説明 |
|------|-----|------|
| `MODEL_REPO_ID` | `SmilingWolf/wd-eva02-large-tagger-v3` | HuggingFace モデルID |
| `TAG_CONFIDENCE_THRESHOLD` | `0.35` | タグ採用の確信度閾値 |
| `IMAGE_SIZE` | `448` | モデル入力画像サイズ (正方形) |
| `DEFAULT_PREFIX` | `.tag/` | デフォルト出力ディレクトリ |
| `DEFAULT_SUFFIX` | `.txt` | デフォルト出力拡張子 |

## 8. ログ・デバッグ

- ログレベル: INFO (デフォルト), DEBUG (詳細)
- ログ出力先: stderr
- フォーマット: `[LEVEL] [TIME] [MODULE] message`

主要なログポイント:
- モデルダウンロード開始・完了
- GPU/CPU の選択
- 画像処理開始・完了
- エラー発生時の詳細情報

## 9. テスト戦略

### 9.1 テストピラミッド

```mermaid
graph TB
    subgraph pyramid["テストピラミッド"]
        E2E["🔴 E2E テスト<br/>全パイプライン<br/>少数・遅い"]
        INT["🟡 統合テスト<br/>モジュール間連携<br/>中程度"]
        UNIT["🟢 ユニットテスト<br/>単一関数・クラス<br/>多数・高速"]
    end
    
    style UNIT fill:#c8e6c9
    style INT fill:#fff9c4
    style E2E fill:#ffccbc
```

### 9.2 テスト構成と対象

```
tests/
├── unit/
│   ├── test_scanner.py         # scan_images() 正動作
│   ├── test_caption.py         # ファイル名生成・出力
│   ├── test_model_manager.py   # キャッシュ検証ロジック
│   └── test_config.py          # 定数値
├── integration/
│   ├── test_tagger_inference.py # モック画像での推論
│   ├── test_pipeline.py         # CLI全体パイプライン
│   └── fixtures/
│       ├── sample_images/       # テスト画像セット
│       └── conftest.py          # pytest フィクスチャ
└── e2e/
    └── test_full_workflow.py    # 実モデルでのテスト
```

### 9.3 テストケース一覧

```mermaid
graph TD
    subgraph scanner_tests["Scanner テスト"]
        S1["✓ 空ディレクトリ → 空イテレータ"]
        S2["✓ ネストされたディレクトリ → 全画像取得"]
        S3["✓ 非画像ファイル → スキップ"]
        S4["✓ シンボリックリンク → 無視"]
    end
    
    subgraph caption_tests["Caption テスト"]
        C1["✓ デフォルト (prefix=.tag/, suffix=.txt)"]
        C2["✓ カスタム prefix"]
        C3["✓ add_parent_name=True → 親ディレクトリ名追加"]
        C4["✓ 既存ファイル → 上書き"]
        C5["✓ 権限なし → PermissionError"]
    end
    
    subgraph tagger_tests["ImageTagger テスト"]
        T1["✓ 画像読み込み成功"]
        T2["✓ 画像フォーマット不正 → ValueError"]
        T3["✓ GPU vs CPU 推論結果一致性"]
        T4["✓ タグフィルタリング (confidence >= 0.35)"]
        T5["✓ メモリ制約下での処理 (CPU fallback)"]
    end
    
    subgraph model_mgr_tests["ModelManager テスト"]
        M1["✓ キャッシュ存在 → DL回避"]
        M2["✓ キャッシュ欠落 → 自動DL"]
        M3["✓ DL失敗 → RuntimeError"]
        M4["✓ ファイルパス生成 OS別"]
    end
    
    subgraph cli_tests["CLI テスト"]
        CL1["✓ 引数解析"]
        CL2["✓ 入力ディレクトリ不存在 → exit 1"]
        CL3["✓ モデルDL失敗 → exit 2"]
        CL4["✓ 進捗バー条件判定"]
    end
    
    subgraph pipeline_tests["パイプラインテスト"]
        P1["✓ 3枚サンプル画像での全処理"]
        P2["✓ 出力ファイルフォーマット確認"]
        P3["✓ エラー途中で続行"]
    end
```

### 9.4 エッジケース一覧

- 空ディレクトリ
- 存在しない画像フォーマット (.bmp, .tiff など)
- 権限なしのディレクトリ
- GPU 非搭載環境 (CPU-only テスト)
- 非常に大きな画像 (メモリオーバーフロー回避)
- ファイル名に特殊文字を含む場合
- パス長が長い場合 (OS制限)
- 同時実行時の並行処理 (将来の拡張対応)

### 9.5 テスト実行方法

```bash
# ユニットテスト
pytest tests/unit/ -v

# 統合テスト
pytest tests/integration/ -v

# E2E テスト (実モデル使用、時間がかかる)
pytest tests/e2e/ -v

# カバレッジ測定
pytest tests/ --cov=limelight_tagger --cov-report=html

# 全テスト実行
pytest tests/ -v
```

## 10. 今後の拡張ポイント

- [ ] タグ確信度閾値のコマンドライン引数化
- [ ] 複数モデル対応
- [ ] ドライラン機能 (出力なしで推論実行)
- [ ] 出力フォーマット指定 (CSV, JSON など)
- [ ] 並列処理 (複数GPU、マルチプロセス)
