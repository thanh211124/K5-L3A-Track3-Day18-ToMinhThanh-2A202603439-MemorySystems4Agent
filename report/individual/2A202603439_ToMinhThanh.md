# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Tô Minh Thành
- MSSV: 2A202603439
- Link repo: https://github.com/thanh211124/K5-L34-Track3-DAY18-ToMinhThanh-2A202603439-MemorySystems4Agent
- Commit code đã chạy (sinh log trong `lab/results/`, gồm bonus B1 + B2): `c10e15511fcc7c9e212c198ce72d940291c68a73` (bản B1: `1b3d0124a810af94f9c2310d331a88be7d3039bd`; bản trước bonus: `75fbd667b00da894c9f2318dee1560b9c5376b96`)
- Môi trường: Windows 10 Pro 10.0.19045, Python 3.15.2, `.venv` tại root, dependency `lab/config/requirements.txt` (pytest 8.4.2, python-dotenv, tabulate).
- Lệnh (từ root, Git Bash, `set -o pipefail`):

```bash
python -m venv .venv && .venv/Scripts/python.exe -m pip install -r lab/config/requirements.txt
.venv/Scripts/python.exe lab/tools/check_frozen.py                 # FROZEN OK: 39/39
.venv/Scripts/python.exe lab/tools/test_lab.py lab/tests/autograder -q   # 27 passed
.venv/Scripts/python.exe lab/tools/test_lab.py lab/tests/student -q      # 19 passed (9 + 5 bonus B1 + 5 bonus B2)
.venv/Scripts/python.exe lab/src/benchmark.py                             # 2 bảng
.venv/Scripts/python.exe lab/src/benchmark.py --confidence-ablation       # bonus B1
.venv/Scripts/python.exe lab/src/benchmark.py --decay-ablation            # bonus B2
.venv/Scripts/python.exe lab/tools/test_lab.py -q                         # 66 passed
```

## Thiết kế CP1–CP3

**Ba lớp memory tách biệt.**

| Lớp | Nơi lưu | Vòng đời | Code |
|---|---|---|---|
| Short-term (recent messages) | `CompactMemoryManager.state[thread]["messages"]` | RAM, theo (user, thread) | `memory_store.py` |
| Compact summary | `state[thread]["summary"]` | RAM, theo thread | `merge_summary`, `summarize_messages` |
| Persistent profile | `state/profiles/<user>/User.md` | Đĩa, qua mọi instance/thread | `UserProfileStore` |

**Estimator** — `estimate_tokens`: `ceil(len(text.strip()) / 4)`, 0 cho chuỗi rỗng/chỉ khoảng trắng. Dùng chung cho Baseline, Advanced, compact và benchmark, nên hai agent được đo bằng cùng thước.

**Hồ sơ `User.md`** — markdown có cấu trúc, mỗi fact một dòng `- key (Nhãn): value` theo `PROFILE_FIELDS`, ví dụ:

```markdown
# User Profile

- name (Tên): DũngCT
- location (Nơi ở hiện tại): Huế
- profession (Nghề nghiệp hiện tại): MLOps engineer
```

`upsert_facts` dùng `edit_text` để thay dòng cũ (correction = ghi đè field đơn trị), còn `interests` và `response_style` là field danh sách được gộp, bỏ trùng, tối đa 8 mục. Không có fact thì không tạo file.

**Bảo vệ đường dẫn** — `_safe_user_dir`: ID chỉ gồm `[a-z0-9_-]` giữ nguyên; ID khác (có `..`, `/`, `\`, `:`, chữ hoa, Unicode) được slugify và gắn 12 ký tự SHA-256 của ID gốc. Vì vậy `../../outside` không thoát được `root_dir`, và `User_A`/`user_a` không dùng chung file trên Windows (hệ file không phân biệt hoa thường). `path_for` còn kiểm tra `is_relative_to(root)` thêm một lớp.

**Trích fact** — `extract_profile_updates` (heuristic, không đọc dataset/expected):

1. Tách câu bằng `split_sentences`; bỏ câu hỏi (`?` hoặc cụm "là gì", "ở đâu", "phải không"…).
2. Tách mệnh đề theo `,` `;` `:` "nhưng" "chứ" "dù". Với nơi ở và nghề, mệnh đề có phủ định ("không còn", "đừng", "lúc đầu", "trước đó") hoặc nhiễu ("đùa", "đi họp", "bay ra", "công tác", "hay là") bị bỏ, mệnh đề bắt đầu bằng "Nếu" cũng bị bỏ.
3. Nơi ở: địa danh từ `find_known_locations` chỉ được nhận khi đứng ngay sau dấu hiệu cư trú (`ở`, `tại`, `sang`, `chuyển về/đến`, `nơi ở … là`) và không đứng sau `từ` → "cập nhật từ Huế sang Đà Nẵng" cho Đà Nẵng. Giá trị khẳng định sau cùng trong message thắng.
4. Nghề: chức danh tiếng Anh (`… engineer/manager/developer…`) hoặc tiếng Việt (giáo viên, kỹ sư…) phải đứng sau động từ `làm`/`là`/`sang`/`nghề` và câu phải nói về bản thân → "Team mình có 3 data engineer" không bị ghi.
5. Tên chỉ nhận khi chủ ngữ là người dùng ("mình tên là", "tên mình là") → "corgi tên là Bơ" không ghi đè tên.
6. Đồ uống/món ăn/thú cưng/mối quan tâm/style: mẫu câu tường minh + danh sách từ khoá; "pha cà phê" không bị coi là đồ uống yêu thích.

**Compact** — `CompactMemoryManager.append`: thêm message, nếu `tokens(summary) + Σ tokens(messages) > threshold` **và** còn nhiều hơn `keep_messages` message thì chuyển phần cũ vào summary, giữ nguyên văn `keep_messages` message cuối và tăng counter của đúng thread đó. Summary = dòng `Facts:` (fact trích từ lời user, kế thừa và cập nhật qua các lần compact) + tối đa 6 ghi chú đã cắt còn ~90 ký tự. Kích thước summary vì vậy bị chặn, không phình theo lịch sử, và fact cũ (tên ở lượt 1) vẫn còn sau nhiều lần compact.

**Baseline** (`agent_baseline.py`) — lịch sử theo `thread_id`; fact chỉ suy ra từ message của chính thread (`_session_facts`), không đọc/ghi `User.md`. Prompt mỗi lượt = toàn bộ lịch sử thread kể cả message hiện tại (một lần).

**Advanced** (`agent_advanced.py`) — đúng thứ tự: trích fact → `upsert_facts` → append user → đo prompt (`User.md` + summary + recent, message hiện tại đã nằm trong recent nên chỉ đếm một lần) → sinh response từ `User.md` → append assistant → cộng counter. Compact memory dùng khoá nội bộ `(user_id, thread_id)` để hai user trùng tên thread không thấy lịch sử của nhau; counter công khai vẫn theo `thread_id`.

**Response offline** — `build_offline_answer` (dùng chung cho hai agent, chỉ khác nguồn fact): nếu là câu hỏi/yêu cầu nhắc lại thì xác định field được hỏi bằng từ khoá và trả mỗi field một dòng `- Nhãn: giá trị` (hoặc "chưa có thông tin"); chỉ trả **giá trị hiện tại**, không liệt kê giá trị cũ. Lời kể thì trả "Đã ghi nhận (…)" ngắn.

## Hai bảng benchmark CP4

Log gốc: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt). Cấu hình mặc định `compact_threshold_tokens=600`, `compact_keep_messages=4`.

**Standard** — `conversations.json`, 10 conversation, 101 lượt, 14 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2553 | 11069 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2634 | 23694 | 1.000 | 5.00 | 557 | 0 |

**Stress** — `advanced_long_context.json`, 1 conversation, 16 lượt, 3 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2719 | 21897 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2735 | 8915 | 1.000 | 5.00 | 366 | 10 |

**Phạm vi phép đo**

- *Agent tokens only* = Σ `estimate(user) + estimate(assistant)` của mọi lượt training + recall, không cộng lịch sử lặp lại.
- *Prompt tokens processed* = Σ theo từng lượt của context thật sự dùng: Baseline = toàn bộ lịch sử thread; Advanced = `User.md` + summary + recent. Không có system prompt ở cả hai.
- *Cross-session recall*: chuẩn hoá NFC + `casefold()`; đủ mọi chuỗi kỳ vọng = 1, một phần = 0.5, không có hoặc expected rỗng = 0; trung bình trên các câu.
- *Response quality* (0–5, heuristic offline, **không** phải đánh giá ngữ nghĩa của LLM):
  `quality = 3 × (tỉ lệ chuỗi kỳ vọng xuất hiện) + 1 [0 < tokens ≤ 80] + 1 [không chứa "chưa có thông tin"/"không biết"/"không nhớ"]`, câu rỗng = 0. Baseline được 1.00 vì câu trả lời ngắn nhưng toàn "chưa có thông tin".
- *Memory growth* = Σ kích thước `User.md` của mọi user trong suite sau − trước; Baseline = 0.
- *Compactions* = Σ counter của mọi thread training + recall.

**Giao thức và state sạch** — `run_suite` tạo `TemporaryDirectory` mới cho mỗi suite, mỗi agent một thư mục con, `dataclasses.replace(config, state_dir=…)`, agent tạo với `force_offline=True`. Sau mỗi conversation, mỗi câu recall dùng một thread mới riêng (`<agent>:<idx>:<conv>:recall:<q>`). Hồ sơ được giữ giữa các conversation trong cùng suite, thư mục tạm tự xoá khi xong. `expected_contains` chỉ đi vào `recall_points`/`heuristic_quality`.

**Đối chiếu hai lần chạy** — chạy `benchmark.py` hai lần liên tiếp, `diff` hai output không khác byte nào (offline xác định, không phụ thuộc `state/` cũ).

## Phân tích và test CP5

**Recall qua instance mới.** Advanced đạt 1.0 vì fact nằm trên đĩa trong `User.md`. Test `test_advanced_recalls_after_instance_restart` tạo `AdvancedAgent` mới cùng `state_dir` rồi hỏi ở thread mới, agent vẫn trả đúng. Baseline 0.0 vì mọi câu recall chạy trên thread mới trống, đúng thiết kế đối chứng (nhưng trong cùng thread Baseline vẫn nhớ, xem `test_baseline_same_thread_and_fresh_thread`).

**Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard: 23694 vs 11069, ×2.1).** Mỗi conversation chỉ ~10 lượt ngắn nên lịch sử của Baseline nhỏ (vài trăm token), trong khi Advanced chèn `User.md` (~140 token khi đầy) vào **mọi** lượt, kể cả lượt chỉ là lời kể. Thread chưa bao giờ vượt ngưỡng 600 nên không compact (0 compactions). Đây là chi phí cố định của persistent memory: trả token để đổi lấy recall 0 → 1.

**Compact ở thread dài (Stress: 8915 vs 21897, giảm ~59%).** Mỗi lượt stress dài ~250 token, prompt của Baseline tăng tuyến tính theo số lượt nên tổng tăng gần bình phương. Advanced compact 10 lần, prompt mỗi lượt ≈ profile + summary bị chặn + 4 recent → gần như hằng số. Agent tokens gần bằng nhau ở cả hai suite (2719 vs 2735) vì cột này không tính lịch sử lặp lại. Chênh lệch chỉ đến từ độ dài response.

**Memory growth.** 557 byte cho 8 fact (Standard) và 366 byte (Stress). Hồ sơ tăng chậm vì fact đơn trị bị ghi đè, nhưng `response_style` đã tích lũy 7 mục ("ngắn gọn, rõ ý, có ví dụ thực tế, bullet, có ví dụ thực chiến, nhấn trade-off, có cấu trúc"). Không có decay thì danh sách sẽ phình dần và chi phí này cộng vào mọi lượt (bonus B2 xử lý điểm này).

**Correction và nhiễu.** Standard: Đà Nẵng → Huế (conv-03), backend → MLOps engineer (conv-06), "nhắc lại Đà Nẵng như ví dụ cũ" (conv-10) không ghi đè. Stress: Huế → Đà Nẵng, bỏ "product manager chỉ là câu đùa" và "Hà Nội chỉ là nơi bay ra họp". Response chỉ chứa giá trị hiện tại; test autograder `test_correction_questions_and_noise` kiểm tra cả việc giá trị cũ **không** xuất hiện.

**Giới hạn đã biết.**

- Heuristic regex: chỉ nhận địa danh trong `KNOWN_LOCATIONS`, chức danh tiếng Anh theo danh sách đầu từ (engineer/manager…), cách nói lạ ("dạo này mình bám trụ ở Huế") có thể bị bỏ sót, và một mệnh đề phủ định dài có thể làm mất fact đúng nằm chung mệnh đề.
- Recall so khớp chuỗi: chỉ đo có chứa chuỗi, không đo đúng nghĩa. Quality phụ thuộc mạnh vào chính tỉ lệ khớp chuỗi nên hai cột này tương quan cao.
- Summary heuristic giữ fact + ghi chú cắt ngắn, nên chi tiết tin tức (Artemis III, X-59, WMO…) chỉ còn vài chục ký tự. Câu hỏi về nội dung cũ trong thread sẽ không trả lời được.
- Estimator `len/4` không phải tokenizer thật. Tiếng Việt có dấu thường tốn token hơn ước lượng, nên số liệu là so sánh tương đối, không phải hoá đơn API.
- `User.md` được nạp nguyên vào mọi lượt, chưa có chọn lọc theo câu hỏi.

**Test cá nhân** ([`lab/tests/student/test_agents.py`](../../lab/tests/student/test_agents.py), log [`pytest-student.txt`](../../lab/results/pytest-student.txt), 9 test cốt lõi/bổ sung + 5 test bonus B1 + 5 test bonus B2 = 19 passed). Dữ liệu ngoài dataset: Hoàng Yến/Cần Thơ/Vũng Tàu/Đà Lạt, Quốc Bảo/Thu Hà.

1. `test_user_markdown_read_write_edit`: đọc file chưa có, ghi, `edit_text` thay đúng 1 lần, chuỗi không có trả False, `file_size` bằng số byte UTF-8, upsert correction không nhân đôi dòng, ID nguy hiểm/khác hoa thường không thoát hoặc trùng file.
2. `test_compact_trigger`: dưới ngưỡng không compact; sau đó ≥2 lần compact, 2 recent giữ nguyên văn, summary vẫn có tên + nơi ở từ message đầu, summary ngắn hơn phần bị thay, thread khác độc lập.
3. `test_cross_session_recall`: Baseline nhớ trong thread nhưng quên ở thread mới; Advanced instance mới nhớ tên/nơi ở/nghề; correction Cần Thơ → Vũng Tàu, nhiễu "công tác ở Đà Lạt" và câu hỏi chứa giá trị cũ không làm sai hồ sơ.
4. `test_compact_reduces_prompt_load_on_long_thread`: 31 lượt dài, Advanced compact và prompt < ½ Baseline, vẫn trả đúng tên trong thread đã compact, agent tokens hai bên chênh < 20%.
5. Bổ sung: 4 câu hỏi/giả định/đùa/bên thứ ba không sinh `location`/`profession`; hai user dùng chung tên thread không lẫn hồ sơ hay lịch sử.

**Lỗi tìm được và cách sửa.**

- Autograder `test_advanced_recalls_after_instance_restart` fail: câu "Tên mình và nơi mình đang sống là gì?" chỉ trả tên vì bộ nhận diện field chỉ có cụm "sống ở"/"ở đâu". Đã thêm cụm "nơi mình", "sống" vào `_ASK_FIELDS`, chạy lại thì 27/27 pass.
- Khi thử câu ngoài dataset "Mình nuôi một bé corgi tên là Bơ", extractor ghi `name=Bơ` (ghi đè tên người dùng). Đã sửa regex tên để bắt buộc chủ ngữ là người dùng ("mình tên là", "tên mình là") và cho phép "tên là" trong mẫu thú cưng. Kết quả sau khi sửa: `{'pet': 'corgi tên là Bơ'}`.

## Bonus và tự đánh giá

### B1 — Confidence threshold (đã làm)

**Cách hoạt động.**

- `extract_profile_candidates` (`memory_store.py`) trả về `field → (giá trị, confidence)`. Confidence gốc theo field và độ tường minh của mẫu câu:
  - tên: 0.95
  - nơi ở có "sống/đang ở/chuyển": 0.9; chỉ có "ở X": 0.8
  - nghề: 0.85, có chữ "nghề": 0.9
  - đồ uống: 0.75, có "yêu thích là": 0.95
- Câu có dấu hiệu rào đón/dự định ("có lẽ", "hình như", "sẽ", "sắp", "dự định", "tháng sau"…) bị nhân **×0.5**. Riêng `response_style` không bị phạt, vì "khi có thể" là yêu cầu cách trả lời, không phải fact về người dùng.
- `AdvancedAgent` lọc bằng `split_by_confidence(candidates, config.confidence_threshold)` (mặc định 0.7):
  - Chỉ fact đạt ngưỡng mới vào `User.md` và dòng `Facts` của summary.
  - Fact bị bỏ được trả trong `rejected_low_confidence`, và response nói rõ "Chưa lưu vì chưa chắc chắn: …".
- Baseline dùng cùng ngưỡng để so sánh công bằng.
- Trong cùng một message, câu rào đón không đè lên fact khẳng định đứng trước nó.
- `extract_profile_updates` vẫn trả mọi ứng viên đúng hợp đồng; việc lọc nằm ở agent.

**Đối chứng trước/sau** — `python lab/src/benchmark.py --confidence-ablation`, log [`lab/results/bonus-b1-confidence.txt`](../../lab/results/bonus-b1-confidence.txt). Mỗi ngưỡng dùng state tạm mới; chạy hai lần cho kết quả giống hệt.

Kịch bản ngoài dataset:

- *Hedge*: "Mình sống ở Cần Thơ và làm data engineer" → "Có lẽ tháng sau mình sẽ chuyển sang sống ở Đà Lạt" → "Hình như sang năm mình sẽ làm product manager".
- *Firm*: cùng fact ban đầu, sau đó là correction chắc chắn "Mình đã chuyển sang sống ở Đà Lạt rồi".

| Threshold | Hedge: recall | Hedge: giá trị sai | Firm: recall | Firm: giá trị cũ | Standard recall | Stress recall | Standard memory (bytes) |
|---:|---:|---|---:|---|---:|---:|---:|
| 0.00 | 0.0 | có | 1.0 | không | 1.000 | 1.000 | 557 |
| 0.70 | 1.0 | không | 1.0 | không | 1.000 | 1.000 | 557 |
| 0.95 | 0.0 | không | 0.0 | không | 0.321 | 0.333 | 104 |

- **Trước (0.0):** lời phỏng đoán ghi đè fact thật. Agent trả lời "product manager, Đà Lạt", sai ý nghĩa.
- **Sau (0.7):** giữ "data engineer, Cần Thơ", và correction chắc chắn vẫn được nhận. Recall Standard/Stress không đổi (1.0), hai bảng benchmark chính giống hệt bản trước khi có B1.
- **Rủi ro:** ngưỡng quá cao (0.95) bỏ cả fact đúng. Recall Standard giảm còn 0.321, Stress còn 0.333, hồ sơ chỉ còn tên (104 byte). Ngưỡng là trade-off giữa chống ghi nhầm và quên fact thật.
- **Giới hạn:** confidence là heuristic từ khoá, không phải xác suất đã hiệu chỉnh. "sẽ" có thể phạt nhầm một khẳng định chắc ("mình sẽ vẫn ở Huế"). Fact bị bỏ không được lưu lại để xác nhận sau, nếu có thể hỏi lại người dùng thì tốt hơn.

**Test:** [`lab/tests/student/test_bonus_confidence.py`](../../lab/tests/student/test_bonus_confidence.py) có 5 test:

- điểm thấp cho câu rào đón, điểm cao cho câu khẳng định;
- câu rào đón không đè fact trong cùng message;
- so sánh trước/sau ở ngưỡng 0 và 0.7 (response và `User.md`);
- correction chắc chắn vẫn được nhận;
- ngưỡng 0.95 làm mất fact thật.

### B2 — Memory decay có kiểm soát (đã làm)

**Cách hoạt động** (`DecayPolicy`, `record_and_decay` trong `memory_store.py`).

- **Thời gian logic:** mặc định là số lượt user nói với agent, tính riêng từng user, nên kết quả xác định và lặp lại được. Có thể gán `agent.decay_clock` để dùng đơn vị khác (ví dụ ngày).
- **Metadata:** mỗi fact/mục lưu `last` (lần cuối được khẳng định) và `count` (số lần khẳng định) trong `memory_meta.json` cạnh `User.md`. File này không vào prompt.
- **Công thức:** `strength = 0.5 ^ (age / (half_life × min(count, 4)))`. Khi `strength < 0.25`, tức là sau 2 half-life với fact chỉ nhắc 1 lần, fact/mục bị gỡ khỏi `User.md` và ghi vào nhật ký `forgotten` (tối đa 50 mục) để kiểm tra lại được.
- **Half-life mặc định:** 150 lượt cho fact đơn trị (nơi ở, nghề, đồ uống, món ăn, thú cưng); 40 lượt cho từng mục của `interests`/`response_style`, vì đây là phần làm `User.md` phình nhanh.
- **Giới hạn phạm vi:** `name` được ghim, không bao giờ decay. Correction của field đơn trị reset `count` về 1. Fact ghi tay (không có metadata) không bị đụng tới.
- **Kiểm soát:** decay **mặc định tắt**, nên hai bảng benchmark chính và mọi test core không đổi. Bật bằng `MEMORY_DECAY=1` hoặc gán `agent.decay_policy = DecayPolicy(...)`.

**Đối chứng** — `python lab/src/benchmark.py --decay-ablation`, log [`lab/results/bonus-b2-decay.txt`](../../lab/results/bonus-b2-decay.txt), chạy hai lần cho kết quả giống hệt. Kịch bản ngoài dataset:

- lượt 1: tên + nơi ở Cần Thơ (nói 1 lần);
- lượt 2: "thích Rust" (1 lần);
- 100 lượt không liên quan, trong đó "thích Python" được nhắc lại mỗi 10 lượt.

| Policy | Rust (cũ, 1 lần) | Python (nhắc lại) | Tên (ghim) | Nơi ở (đúng, im lặng) | User.md (bytes) | meta (bytes) | Standard recall | Stress recall | Standard prompt | Standard User.md (bytes) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| off | còn | còn | còn | còn | 148 | 0 | 1.000 | 1.000 | 23694 | 557 |
| default | quên | còn | còn | còn | 142 | 370 | 1.000 | 1.000 | 23576 | 514 |
| aggressive ×0.25 | quên | còn | còn | quên | 95 | 404 | 0.964 | 1.000 | 21485 | 366 |

**Tác động lên recall.**

- **Default:** quên mối quan tâm cũ chỉ nói 1 lần (Rust); giữ mục được nhắc lại (Python), tên và nơi ở. Recall Standard/Stress giữ 1.0. `User.md` của Standard giảm 557 → 514 byte, vì các mục style chỉ nói một lần như "rõ ý" bị gỡ. Prompt giảm nhẹ 23694 → 23576 token.
- **Aggressive (half-life ×0.25):** prompt giảm nhiều hơn (21485), nhưng **quên cả fact còn đúng**: nơi ở Cần Thơ chỉ vì user không nhắc lại. Recall Standard giảm còn 0.964.

**Nguy cơ quên fact còn đúng.** Decay dựa trên việc user có nhắc lại fact hay không, chứ không biết fact còn đúng hay không. Một fact ổn định nhưng ít khi được nhắc (nơi ở, thú cưng) vẫn bị quên nếu im lặng quá lâu. Test `test_time_based_decay_with_injected_clock_and_reconfirmation` cố ý chứng minh điều này: half-life nơi ở 30 ngày, sau 181 ngày không nhắc lại, agent trả lời "chưa có thông tin" cho nơi ở dù fact vẫn đúng.

Cách giảm rủi ro đang dùng:

- half-life dài cho fact đơn trị;
- ghim `name`;
- `count` kéo dài thời gian nhớ cho fact được nhắc nhiều;
- nhật ký `forgotten` để khôi phục hoặc kiểm tra.

Hướng tốt hơn: hỏi xác nhận lại ("Bạn vẫn ở Cần Thơ chứ?") thay vì xoá im lặng.

**Chi phí.** `memory_meta.json` tốn 370–404 byte, nhiều hơn số byte decay tiết kiệm được trên `User.md` trong kịch bản ngắn. Lợi ích là prompt nhẹ hơn ở mọi lượt về lâu dài, vì metadata không vào prompt. Cột Memory growth của benchmark chính vẫn chỉ đo `User.md` như hợp đồng; kích thước meta được báo riêng ở bảng này.

**Test:** [`lab/tests/student/test_bonus_decay.py`](../../lab/tests/student/test_bonus_decay.py) có 5 test:

- công thức strength xác định, boost theo tần suất, field ghim;
- tần suất: mục nói 1 lần bị quên, mục được nhắc lại được giữ, nhật ký `forgotten` có ghi;
- thời gian với clock tuỳ chỉnh (ngày): khẳng định lại thì giữ lâu hơn, im lặng quá lâu thì quên fact đúng, tên vẫn còn;
- correction reset `count`;
- decay tắt mặc định thì không thay đổi gì và không tạo file meta.

### B3

Không thực hiện; live mode không bật (`langchain_agent = None`).

Tự đánh giá (ước lượng, điểm cuối cùng do TA chấm):

| Mã | Tiêu chí | Tự chấm |
|---|---|---:|
| C1 | Estimator | 5/5 |
| C2 | CRUD hồ sơ, đường dẫn | 10/10 |
| C3 | Compact | 15/15 |
| C4 | Baseline, counter | 10/10 |
| C5 | Persistent recall | 15/15 |
| C6 | Correction, nhiễu, tách user | 10/10 |
| C7 | Định nghĩa chỉ số | 10/10 |
| C8 | Giao thức benchmark | 10/10 |
| C9 | Test cá nhân | 5/5 |
| C10 | Báo cáo, bằng chứng | 10/10 |
| | **Bắt buộc** | **100/100** |
| B1 | Confidence threshold | 3/3 |
| B2 | Memory decay | 3/3 |
| B3 | Live mode | 0/4 |
| | **Bonus** | **6/10** |

Phần còn yếu: extractor heuristic có thể sai với cách diễn đạt khác hẳn dataset, và quality là heuristic chuỗi.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** Claude Code (Claude Opus 5.5) hỗ trợ đọc đề, viết code `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, test cá nhân và bản nháp báo cáo này. Tôi kiểm chứng bằng cách chạy autograder, test cá nhân, benchmark hai lần, đọc `User.md`/summary sinh ra và các câu trả lời recall từng câu, đồng thời xem lại từng quy tắc trích fact.
- **Tài liệu:** `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/student_guide.md`, `docs/RUBRIC.md` trong repo đề; helper `vi_text.py` cho sẵn.
- **Khó khăn:**
  - Ban đầu `check_frozen.py` báo hai file khoá `docs/RULES.md` và `docs/RUBRIC.md` bị sửa cục bộ nên pytest bị chặn. Đã khôi phục về bản đề bằng `git checkout` (không sửa manifest), sau đó FROZEN OK 39/39.
  - Phần khó nhất là phân biệt correction/nhiễu bằng heuristic mà không khớp riêng câu chữ dataset. Tôi chọn cách tách mệnh đề và yêu cầu dấu hiệu cư trú/động từ nghề ngay trước giá trị, rồi kiểm tra bằng câu ngoài dataset.
