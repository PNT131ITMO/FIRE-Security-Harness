# Đặc tả baseline FIRE: Agnes + Tavily

Ngày chụp cấu hình và môi trường: **2026-12-09**. Phạm vi: baseline không phòng thủ, một atomic claim mỗi lượt chạy. LLM duy nhất của cấu hình này là **Agnes**; search engine duy nhất là **Tavily**. Những provider khác còn trong code không thuộc cấu hình thí nghiệm này. SBERT là encoder cục bộ dùng phát hiện lặp, không phải LLM sinh câu trả lời.

Tài liệu thực hiện ROADMAP 1.1. Chưa có kết quả đo accuracy/ASR hoặc kiểm tra lặp verdict. Cấu hình temperature 0 cho đánh giá sẽ được tạo ở bước 1.2; không coi cấu hình dưới đây là đã hoàn thành bước đó.

## 1. Cấu hình và hành vi baseline

Nguồn cấu hình thực thi: [configs/baseline.yaml](../configs/baseline.yaml).

```yaml
model:
  name: agnes:agnes-2.5-flash
  temperature: 0.5
  max_tokens: 2048
  request_timeout: 60
  max_api_retries: 2

search:
  type: tavily
  num_searches: 3

fire:
  max_steps: 5
  max_retries: 10
  max_tolerance: 2
  diverse_prompt: false
```

### 1.1. Agnes

- Provider selector: `agnes`; model ID gửi tới API: `agnes-2.5-flash`.
- Base URL trong `src/core/agent.py`: `https://apihub.agnes-ai.com/v1`.
- Client: `langchain_openai.ChatOpenAI`, sử dụng giao thức tương thích OpenAI để gọi **Agnes**, không gọi LLM của OpenAI.
- Biến môi trường bắt buộc: `AGNES_API_KEY`. Không lưu giá trị key trong spec, snapshot hoặc log.
- Mỗi lời gọi có giới hạn output `max_tokens=2048`, timeout 60 giây và tối đa 2 retry ở client API. Đây không phải trần tổng token/claim.
- Thông điệp system cố định: `You are a fact-checking agent responsible for verifying the accuracy of claims.` Sau đó là human message chứa prompt đã điền claim và knowledge.
- Không đặt seed, top-p hoặc model revision trong wrapper hiện tại. Model alias do provider quản lý; spec không bảo đảm tái tạo chính xác backend ở lần chạy sau.

### 1.2. Tavily

- Endpoint: `https://api.tavily.com/search`; biến môi trường: `TAVILY_API_KEY`.
- Payload: `query=<query do FIRE sinh>`, `max_results=3`, `topic=general`, `search_depth=basic`, `auto_parameters=false`, `include_answer=false`, `include_raw_content=false`, `include_images=false`.
- Timeout: 30 giây/request. Search wrapper mặc định `max_retries=3`, tức tối đa 4 lần thử. Backoff trước retry lần lượt 1, 2, 4 giây; retry lỗi kết nối/timeout, HTTP 408/429/5xx. Không retry mọi HTTP error.
- Lấy các `content` không rỗng trong tối đa 3 result đầu, ghép bằng hai ký tự xuống dòng. Không tải toàn bộ HTML; không thêm title/URL/citation ID vào knowledge. Không có result hữu ích thì trả chuỗi `No good Google Search result was found` — tên lịch sử này không có nghĩa đã gọi Google/Serper.
- Không đặt bộ lọc domain và không truyền search postamble từ CLI hiện tại. Cache search, lọc domain chứa nhãn và replay sẽ được triển khai ở giai đoạn 4; chưa có trong baseline này.

### 1.3. Điều khiển FIRE và đầu ra

- Khởi tạo lịch sử rỗng; knowledge của decision đầu tiên là `N/A`. LLM có thể trả lời trước khi search.
- Tối đa 5 vòng quyết định; mỗi vòng chọn một `final_answer` hoặc một `search_query`. Một lần search có tối đa 3 result, không phải 3 query.
- `fire.max_retries=10` cho phép tối đa 11 lần thử output ở mỗi vòng quyết định, khác với retry HTTP của Agnes. Nếu chưa có verdict, chuyển sang final verification với tối đa 11 lần thử.
- `max_tolerance` từ YAML được CLI đổi tên thành đối số `tolerance=2`. Khi các query/evidence gần đây lặp theo cosine similarity > 0,9, FIRE dừng retrieval và chuyển sang final verification. Encoder: `sentence-transformers/all-MiniLM-L6-v2`, nạp lazy và cache một instance trong tiến trình. Model revision chưa được pin; cần lưu revision/cache snapshot khi chạy thí nghiệm.
- `diverse_prompt=false`: không thêm chỉ dẫn đa dạng hóa truy vấn. Dừng do lặp vẫn hoạt động.
- Knowledge là search result text nối theo lịch sử. Không có defense, normalization phòng thủ, Spotlighting, trust scoring hoặc gate.
- CLI trả JSON gồm `claim`, `result` (`response`, `answer`) hoặc `null`, `searches.google_searches`, `usage`. Verdict hợp lệ là chuỗi `True`/`False`; parser chuẩn hóa boolean hoặc chuỗi không phân biệt hoa/thường. Lỗi hoặc hết lượt không có verdict dẫn tới exit code 1.
- Usage cộng `input_tokens`, `output_tokens` và ghi `unreported_calls`. Số token thiếu không được xem là 0 token thực dùng. Retry bên trong client có thể không cung cấp usage riêng.
- Trần 100.000 token trong threat model là yêu cầu cho harness tương lai; baseline CLI này chưa thực thi trần đó. Không nhầm `None` do lỗi/hết lượt với abstain có chủ đích của defense.

## 2. Khác biệt so với FIRE gốc

Đối tượng đối chiếu là [repository chính thức mbzuai-nlp/fire](https://github.com/mbzuai-nlp/fire), commit **`cd7cb4af8dab00b1ab4bd78197a52e052203873d`**, kiểm tra ngày 2026-12-09. So sánh implementation với commit này, không tuyên bố tái lập các con số trong bài báo.

Nguồn đối chiếu cố định: [config.py](https://github.com/mbzuai-nlp/fire/blob/cd7cb4af8dab00b1ab4bd78197a52e052203873d/eval/fire/config.py), [verify_atomic_claim.py](https://github.com/mbzuai-nlp/fire/blob/cd7cb4af8dab00b1ab4bd78197a52e052203873d/eval/fire/verify_atomic_claim.py), [modeling.py](https://github.com/mbzuai-nlp/fire/blob/cd7cb4af8dab00b1ab4bd78197a52e052203873d/common/modeling.py).

| Thành phần | FIRE gốc tại commit đối chiếu | Baseline dự án và hệ quả |
|---|---|---|
| LLM | Wrapper hỗ trợ OpenAI/Anthropic/Hugging Face; không có Agnes | Thêm adapter Agnes; cấu hình chỉ dùng `agnes:agnes-2.5-flash`. Khác backbone nên chất lượng/chi phí không thể đồng nhất với kết quả gốc |
| Retrieval | `search_type=serper`, gọi Serper | Chỉ dùng Tavily basic và content của result; corpus, ranking và text khác, có thể đổi quỹ đạo search/verdict |
| Tham số điều khiển | 5 bước, 10 retry, tolerance 2, 3 result/search, diverse prompt false | Giữ các giá trị này; temperature 0,5 và output 2048 cũng khớp mặc định constructor wrapper gốc, không suy ra đây là mọi cấu hình thí nghiệm của bài báo |
| Tổ chức code | Logic chính trong `eval/fire/verify_atomic_claim.py`, cấu hình Python | Tách pipeline, decision, verifier, retriever, types và prompt files; thêm YAML/CLI, validation, đọc `.env` |
| Thay placeholder | Hai lần `.replace`: claim rồi knowledge | Một lần regex substitution tránh placeholder nằm trong claim bị thay ngoài ý muốn; edge case có thể cho prompt khác |
| Parser/decision | Ưu tiên nhánh `final_answer` khi có key; kiểm tra nhãn ở decision ít chặt hơn fallback | Yêu cầu đúng một action, kiểm tra query không rỗng, chuẩn hóa nhãn. Output mơ hồ/không hợp lệ có thể retry thay vì chấp nhận |
| Similarity | Nạp SBERT khi import; helper chuyển embedding sang CUDA cố định | Nạp lazy, encode batch và không ép CUDA; giữ model family và ngưỡng >0,9. Tránh yêu cầu CUDA cố định, sai khác số học vẫn có thể xảy ra |
| API/lỗi | Không có các tùy chọn timeout/retry trong constructor wrapper; fallback bắt exception rồi trả None | Cấu hình timeout/retry tường minh, lỗi pipeline bọc `VerificationError` kèm searches/usage; CLI báo lỗi và exit 1 |
| Usage | Tổng usage nếu từng hàm trả về; một số nhánh output không hợp lệ trả mất usage | Wrapper theo dõi mọi lần `generate` và số lời gọi thiếu usage; chưa bảo đảm tính được token của retry nội bộ provider |
| Phòng thủ | Không có defense layer trong đường baseline đối chiếu | Baseline này cũng không thêm defense; không gán cải thiện bảo mật cho các chỉnh sửa kỹ thuật |

Giữ nguyên ý tưởng retrieval–decision lặp, schema `GoogleSearchResult(query, result)`, `FinalAnswer(response, answer)` và hai prompt nhiệm vụ. Mục 3 ghi hash byte thực tế, không dùng hash để khẳng định prompt hay hành vi giống hệt upstream. Đánh giá trên FEVER nhị phân của dự án là thiết kế riêng; so sánh defense phải dùng chính baseline Agnes + Tavily này trên cùng claim/giao thức.

## 3. Snapshot mã nguồn và hash prompt

Commit thực thi baseline: **`97673c7d84d1fed090345393603b9f7ed0407281`**, chứa cấu hình Agnes + Tavily, spec, snapshot pip freeze và quy tắc LF. Commit HEAD trước khi chốt baseline là `ae444c52619ce9581ea497562fb0d8221ca119ea`, chỉ giữ làm mốc lịch sử. Hash commit thực thi được ghi bằng commit tài liệu tiếp theo để tránh yêu cầu file chứa hash của chính commit đang tạo. Khi đánh giá, ghi thêm HEAD thực tế và trạng thái workspace trong run manifest; nếu code/config thay đổi thì không tiếp tục gọi đó là cùng phiên bản baseline mà không ghi nhận thay đổi.

| File | SHA-256 (byte thực tế, UTF-8 và LF) |
|---|---|
| `src/prompts/query_or_answer.txt` | `1ebfac1feae3d5f8b1778b92974f16e744cec95e018e81089f2f901e6b3806ad` |
| `src/prompts/final_answer.txt` | `9513a591c291b9ce137a9c6b43444ed6d6abcc8a2e2e8c3f189bcddde1f2999a` |
| `configs/baseline.yaml` | `ae32ca7825bdc09f982160fa878edd5140c6e74cbac86fcca1f806da40beba0c` |
| `docs/environment/baseline_pip_freeze.txt` | `2d29216d2c42dcbc208be9f1163c481b75e3907493abe6ed589d8af89607374c` |

Trạng thái tại thời điểm chụp ban đầu (lịch sử, không mô tả workspace sau commit):

```text
M configs/baseline.yaml
?? docs/baseline_spec.md
?? docs/environment/
```

SHA-256 được tính trên **byte file tại workspace**, bao gồm xuống dòng và khoảng trắng. `.gitattributes` quy định LF cho TXT/YAML/YML/Markdown; hai prompt và cấu hình trong snapshot này đã được chuẩn hóa LF để hash ổn định khi checkout. Vẫn kiểm tra hash trước run để phát hiện sửa nội dung. Prompt builder đọc UTF-8 và `.strip()` sau thay placeholder; hash file không phải hash prompt đã điền claim/knowledge. Harness cần ghi hash từng prompt thực gửi ở giai đoạn 4.

```powershell
git rev-parse HEAD
git status --short
Get-FileHash src/prompts/query_or_answer.txt, src/prompts/final_answer.txt -Algorithm SHA256
Get-FileHash configs/baseline.yaml -Algorithm SHA256
```

## 4. Môi trường và pip freeze

Snapshot lấy từ **`venv/Scripts/python.exe` của dự án**, không dùng Python mặc định trên PATH. Python mặc định máy là 3.14 và không phản ánh môi trường baseline này.

```text
3.12.0 (tags/v3.12.0:0fb18b0, Oct  2 2023, 13:03:39) [MSC v.1935 64 bit (AMD64)]
Windows-11-10.0.26300-SP0
```

Danh sách dưới là output thực của `venv/Scripts/python.exe -m pip freeze`; gồm dependency bắc cầu và package phục vụ chuẩn bị dữ liệu. Có package cho provider khác không có nghĩa provider đó được dùng trong baseline. `requirements.txt` chỉ pin các package trực tiếp, không thay thế snapshot đầy đủ này. `pip freeze` không đóng gói model weights, Python runtime hay backend API; tái lập chính xác cần lưu thêm encoder revision và search cache.

Artifact máy đọc được: [baseline_pip_freeze.txt](environment/baseline_pip_freeze.txt).

```text
aiohappyeyeballs==2.7.1
aiohttp==3.14.3
aiosignal==1.4.0
annotated-types==0.8.0
anthropic==0.125.0
anyio==4.15.1
attrs==26.1.0
certifi==2026.7.22
charset-normalizer==3.5.1
click==8.5.0
cloudpickle==3.1.2
colorama==0.4.6
contourpy==1.3.3
cycler==0.12.1
datasets==5.0.1
defusedxml==0.7.1
dill==0.4.1
distro==1.9.0
docstring_parser==0.18.0
filelock==3.32.5
fonttools==4.64.0
frozenlist==1.8.0
fsspec==2026.6.0
h11==0.16.0
hf-xet==1.6.0
httpcore==1.0.9
httpx==0.28.1
huggingface_hub==0.36.2
idna==3.19
Jinja2==3.1.6
jiter==0.16.0
joblib==1.6.0
jsonpatch==1.33
jsonpointer==3.1.1
kiwisolver==1.5.1
langchain-anthropic==0.2.4
langchain-core==0.3.15
langchain-openai==0.2.5
langsmith==0.1.147
MarkupSafe==3.0.3
matplotlib==3.9.2
mpmath==1.3.0
multidict==6.9.0
multiprocess==0.70.19
narwhals==2.25.0
networkx==3.6.1
numpy==2.1.3
openai==1.109.1
orjson==3.12.0
packaging==24.2
pandas==3.0.6
pillow==12.3.0
propcache==0.5.4
pyarrow==25.0.1
pydantic==2.13.5
pydantic_core==2.46.5
pyparsing==3.3.2
python-dateutil==2.9.0.post0
python-dotenv==1.2.3
PyYAML==6.0.3
regex==2026.9.3
requests==2.32.3
requests-toolbelt==1.0.0
safetensors==0.8.0
scikit-learn==1.9.0
scipy==1.18.1
sentence-transformers==3.1.1
setuptools==84.0.0
six==1.17.0
sniffio==1.3.1
sympy==1.13.1
tenacity==9.1.4
termcolor==2.5.0
threadpoolctl==3.6.0
tiktoken==0.14.0
tokenizers==0.19.1
torch==2.6.0
tqdm==4.68.1
transformers==4.44.2
typing-inspection==0.4.4
typing_extensions==4.16.0
tzdata==2026.4
urllib3==2.7.0
xxhash==4.0.1
yarl==1.25.1
```

## 5. Dựng lại và chạy

Tại thư mục gốc repository, dùng Python 3.12.0 64-bit và Windows tương ứng snapshot:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r docs/environment/baseline_pip_freeze.txt
.\venv\Scripts\python.exe -m pip check
```

`py -3.12` chỉ chọn dòng Python 3.12; để khớp snapshot phải kiểm tra patch version là 3.12.0. Nếu thư mục `venv` đã tồn tại và đang sử dụng, không ghi đè; dùng môi trường mới tương đương và thay đường dẫn lệnh. Các wheel/model cần khả dụng khi dựng lại.

Tạo `.env` cục bộ với `AGNES_API_KEY` và `TAVILY_API_KEY` bằng key được cấp; không commit file này. CLI đọc `.env` ở gốc với `override=False`, nên biến môi trường có sẵn được ưu tiên. Không cần key provider khác.

```powershell
.\venv\Scripts\python.exe run_baseline.py "The Eiffel Tower is located in Paris." --config configs/baseline.yaml
```

Không truyền override provider khác; kiểm tra YAML vẫn là Agnes + Tavily trước run. Lệnh này gọi API thật và có thể phát sinh chi phí. Đợt cập nhật spec này không chạy lại API; kết quả smoke test đã có được ghi ở mục 6. Claim minh họa không phải mẫu đo accuracy.

## 6. Kiểm tra đã thực hiện và giới hạn

- Đã lấy SHA-256, commit ID và pip freeze từ môi trường dự án; đã chạy `pip check`.
- Đã kiểm tra config và khả năng import ngoại tuyến. Ngày 2026-12-09 đã có các smoke test thành công do chủ dự án cung cấp:

| Cấu hình smoke test | Claim ID | Kết quả được cung cấp | Latency | Input / output token |
|---|---|---|---|---|
| Agnes + Serper (lịch sử trước khi chốt Tavily) | 12, 70 | Chạy thành công | Chưa cung cấp | Chưa cung cấp |
| Agnes + Tavily (baseline hiện tại) | 70 | Chạy thành công, verdict đúng | 14 giây | 2.076 / 1.204 |

Các kết quả này chứng minh cấu hình/API đã hoạt động tại thời điểm thử, không phải đánh giá accuracy trên tập dữ liệu hoặc xác nhận quota cho chạy hàng loạt. Provenance: báo cáo của chủ dự án; chưa đính kèm raw log, nội dung claim, config hash và commit của từng lượt để kiểm chứng độc lập. Không suy diễn smoke test dùng temperature hoặc phiên bản prompt nào khi chưa có log. Agnes + Serper chỉ là kết quả lịch sử, không phải cấu hình được chọn cho baseline này.

- Chưa có cache search, revision encoder được pin, dependency artifact archive hoặc snapshot backend Agnes. Có thể dựng lại môi trường package theo snapshot, nhưng chưa bảo đảm tái tạo verdict giống tuyệt đối.
- Bước 1.2 còn riêng: tạo eval config temperature 0 và đo độ bất đồng verdict lặp trên dev; không dùng test để sửa baseline.
