# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Đỗ Minh Phúc
**Nhóm:** C401-C5
**Ngày:** 10/4/2026

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**

> **High Cosine Similarity** có nghĩa là hai vector trong không gian đa chiều đang hướng về cùng một phía (gần như trùng nhau về góc), cho thấy nội dung ngữ nghĩa hoặc đặc trưng của chúng cực kỳ giống nhau bất kể độ dài hay kích thước của dữ liệu

**Ví dụ HIGH similarity:**

- **Sentence A:** "Chiếc điện thoại này hết pin nhanh quá."
- **Sentence B:** "Thiết bị này tụt pin kinh khủng."
- **Tại sao tương đồng:**
  - **Về mặt ngữ nghĩa (Semantic):** Mặc dù từ vựng khác nhau hoàn toàn ("điện thoại" vs "thiết bị", "hết pin nhanh" vs "tụt pin kinh khủng"), nhưng chúng cùng hướng tới một vật thể với cùng một vấn đề.
  - **Trong không gian Vector:** Khi chuyển đổi qua Embedding, các vector này sẽ nằm rất sát nhau và hướng về cùng một phía (góc giữa 2 vector này cũng sẽ bé) vì chúng cung mô tả cùng một ý định của người dùng

**Ví dụ LOW similarity:**

- **Sentence A:** "Con chuột này bị hỏng nút bấm trái."
- **Sentence B:** "Con chuột đang ăn miếng phô mai ở góc bếp."
- **Tại sao khác:**
  - **Sự đa nghĩa (Polysemy):** Cả hai câu đều chứa từ "Con chuột", nếu chỉ so khớp từ vựng (Lexical overlap) thì ta tưởng chúng giống nhau. Tuy nhiên, AI sẽ nhận diện ngữ cảnh: Một bên là **thiết bị ngoại vi (Hardware)** , một bên là **động vật (Biological)** .
  - **Trong không gian Vector:** Hai vector này sẽ hướng về hai vùng hoàn toàn khác nhau (vùng "Công nghệ" và vùng "Thế giới động vật"), dẫn đến một góc **$\theta$** rất lớn giữa chúng.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**

> _Cosine Similarity được ưu tiên vì nó chỉ tập trung vào **hướng** (ngữ nghĩa), giúp tránh việc AI đánh giá sai lệch khi một văn bản quá dài và một văn bản quá ngắn dù chúng có cùng nội dung. Trong khi đó, Euclidean distance bị ảnh hưởng bởi độ dài (magnitude), khiến các tài liệu dài dễ bị coi là khác biệt hoàn toàn so với tài liệu ngắn._

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**

> step = chunk_size - overlap = 500 - 50 = 450
>
> num_chunks = ceil((10,000 - 50) / (500 - 50))
> = ceil(9,950 / 450)
> = ceil(22.11)
> = 23 chunks
>
> Đáp án: 23 chunks

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**

> step = chunk_size - overlap = 500 - 100 = 400
>
> num_chunks = ceil((10,000 - 100) / (500 - 100))
> = ceil(9,900 / 400)
> = ceil(24.75)
> = 25 chunks
>
> Nếu tăng overlap lên 100, lúc này chunk count tăng lên thành 25
>
> Overlap nhiều hơn khi cần giữ ngữ cảnh liên tục, giảm mất thông tin và tăng độ chính xác. Tuy nhiên, lại cần lưu trữ nhiều hơn, cũng như xử lý tính toán nhiều hơn dẫn đến xử lý chậm hơn.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Luật hình sự Việt Nam

**Tại sao nhóm chọn domain này?**

> Bộ luật Hình sự là văn bản pháp luật có cấu trúc rõ ràng (Phần → Chương → Điều → Khoản → Điểm), nội dung phong phú với 426 Điều, 26 Chương — rất phù hợp để thử nghiệm các chiến lược chunking khác nhau. Đồng thời, đây là lĩnh vực có nhu cầu tra cứu thực tế cao, giúp đánh giá chất lượng retrieval một cách có ý nghĩa.

### Data Inventory

| #   | Tên tài liệu                            | Nguồn              | Số ký tự | Metadata đã gán                |
| --- | --------------------------------------- | ------------------ | -------- | ------------------------------ |
| 1   | Bộ luật Hình sự 2015 (số 100/2015/QH13) | thuvienphapluat.vn | 562,623  | source, chapter, article_range |
| 2   |                                         |                    |          |                                |
| 3   |                                         |                    |          |                                |
| 4   |                                         |                    |          |                                |
| 5   |                                         |                    |          |                                |

### Metadata Schema

Metadata được tự động extract từ nội dung chunk bằng regex (xem `extract_metadata()` trong `run_benchmark.py`):

| Trường metadata         | Kiểu   | Ví dụ giá trị               | Tại sao hữu ích cho retrieval?                                     |
| ----------------------- | ------ | --------------------------- | ------------------------------------------------------------------ |
| source                  | string | `"Bo-luat-hinh-su"`         | Xác định nguồn tài liệu khi store chứa nhiều văn bản               |
| chunk_index             | int    | `42`                        | Giữ thứ tự chunk để tái tạo ngữ cảnh liên tục                      |
| chapter                 | string | `"XVII"`                    | Filter theo chương — ví dụ chỉ tìm trong "Các tội xâm phạm sở hữu" |
| chapter_title           | string | `"Các tội xâm phạm sở hữu"` | Hiển thị tên chương cho người dùng                                 |
| article / article_range | string | `"173"` / `"173-175"`       | Xác định Điều luật cụ thể trong chunk, hỗ trợ trích dẫn chính xác  |

Coverage: 64% chunks có article info, 4% có chapter info (do tên chương chỉ xuất hiện 1 lần đầu mỗi chương).

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên Bộ luật Hình sự (562,623 ký tự) với embedding model `all-MiniLM-L6-v2`:

| Tài liệu        | Strategy                                      | Chunk Count | Avg Length | Preserves Context?                                            |
| --------------- | --------------------------------------------- | ----------- | ---------- | ------------------------------------------------------------- |
| Bo-luat-hinh-su | FixedSizeChunker (chunk_size=500, overlap=50) | 1,251       | 500 chars  | Thấp — cắt giữa câu, giữa Điều luật                           |
| Bo-luat-hinh-su | SentenceChunker (max_sentences=5)             | 671         | 835 chars  | Trung bình — giữ câu trọn vẹn nhưng có thể trộn nhiều Điều    |
| Bo-luat-hinh-su | RecursiveChunker (chunk_size=500)             | 1,447       | 387 chars  | Trung bình — tách theo paragraph nhưng vẫn cắt ngang Điều dài |

### Strategy Của Tôi

**Loại:** ParentChildChunker (custom strategy)

**Mô tả cách hoạt động:**

> ParentChildChunker tách văn bản pháp luật theo cấu trúc phân bậc: trước tiên nhận diện từng "Điều" bằng regex, mỗi Điều trở thành một **parent chunk** chứa toàn bộ nội dung. Khi search, hệ thống embed và so sánh ở cấp parent, đảm bảo trả về nguyên khối Điều luật thay vì mảnh vỡ bị cắt ngang. Nhờ vậy, Agent nhận được context trọn vẹn để sinh câu trả lời chính xác.

**Tại sao tôi chọn strategy này cho domain nhóm?**

> Bộ luật Hình sự có cấu trúc phân bậc rõ ràng (Điều → Khoản → Điểm), mỗi Điều là một đơn vị pháp lý độc lập. Các strategy baseline (Fixed, Sentence, Recursive) đều cắt ngang Điều luật, khiến context bị đứt gãy — ví dụ Q3 (Điều 51 có 22 tình tiết) bị SentenceChunker cắt mất phần đầu. ParentChildChunker khai thác đúng cấu trúc này, giữ nguyên toàn bộ Điều.

**Code snippet (nếu custom):**

```python
class ParentChildChunker:
    """Tách văn bản pháp luật theo cấu trúc Điều (Article)."""
    def chunk(self, text: str) -> list[str]:
        # Split by "Điều N." pattern — each article becomes one chunk
        articles = re.split(r'(?=\*\*Điều\s+\d+)', text)
        return [a.strip() for a in articles if a.strip()]
```

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu        | Strategy                        | Chunk Count | Avg Length | Retrieval Quality?                                      |
| --------------- | ------------------------------- | ----------- | ---------- | ------------------------------------------------------- |
| Bo-luat-hinh-su | SentenceChunker (best baseline) | 671         | 835        | Thấp — chunk bị cắt ngang Điều, Agent thiếu context     |
| Bo-luat-hinh-su | **ParentChildChunker**          | ~426        | ~1,300     | **7.3/10** — giữ nguyên Điều, cosine similarity cao hơn |

### So Sánh Với Thành Viên Khác

| Thành viên         | Strategy                         | Retrieval Score (/10) | Điểm mạnh                                                                         | Điểm yếu                                                                     |
| ------------------ | -------------------------------- | --------------------- | --------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| **_Đỗ Minh Phúc_** | **_ParentChildChunker_**         | 7.3                   | Giữ nguyên Điều luật, context trọn vẹn                                            | Chunk lớn (~1300 chars), embedding EN yếu tiếng Việt                         |
| Nguyễn Khánh Nam   | RecursiveChunker, chunk_size=200 | 6.7                   | Chunk nhỏ tăng độ chính xác truy xuất, giảm nhiễu, phù hợp dữ liệu có cấu trúc rõ | Chunk size 200 dễ mất ngữ cảnh, tăng số lượng chunk tốn tài nguyên retrieval |
| Nguyễn Minh Hiếu   | SentenceChunker                  | 4.5                   | Chia đúng theo câu, ngữ nghĩa rõ ràng, dễ hiểu với embedding model                | Mất context nếu thông tin nằm ở nhiều câu liên tiếp, chunk size không đều    |
| Lê Tú Nam          | RecursiveChunker                 | 4.2                   | Giữ ngữ cảnh tốt, chia theo cấu trúc văn bản, giảm cắt giữa câu                   | Phức tạp hơn khi triển khai, chunk không đều kích thước                      |
| Chu Minh Quân      | RecursiveChunker, chunk_size=200 | 7.2                   | Giữ ngữ cảnh tốt, tận dụng cấu trúc đơn vị câu                                    | Khó implement hơn, chi phí tính toán cao hơn                                 |
| Lê Hữu Hưng        | RecursiveChunker, chunk_size=500 | 4.3                   | Tôn trọng ranh giới Điều/khoản, chunk coherent với cấu trúc pháp lý               | 1447 chunks nhỏ (avg 387 chars), nhiều chunk quá, score dàn đều              |

**Strategy nào tốt nhất cho domain này? Tại sao?**

> ParentChildChunker (7.3) và RecursiveChunker với chunk_size=200 (Quân: 7.2, Khánh Nam: 6.7) cho kết quả tốt nhất. Với domain luật hình sự, việc giữ nguyên ngữ cảnh Điều/khoản là yếu tố quyết định — ParentChildChunker làm tốt nhờ embed child nhưng trả về parent trọn vẹn, còn RecursiveChunker chunk_size nhỏ giúp tăng precision khi match. Các strategy cắt cơ học (FixedSize, Sentence) đều dưới 4.5 vì phá vỡ cấu trúc pháp lý.

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:

> Dùng regex để tách câu đảm bảo giữ lại dấu chấm câu trong kết quả. Sau đó strip whitespace và loại bỏ chuỗi rỗng. Gộp mỗi `max_sentences_per_chunk` câu thành 1 chunk. Edge case: text rỗng trả về `[]`, `max_sentences_per_chunk < 1` được clamp thành 1.

**`RecursiveChunker.chunk` / `_split`** — approach:

> Algorithm đệ quy thử từng separator theo thứ tự ưu tiên `["\n\n", "\n", ". ", " ", ""]`. Với mỗi separator, split text rồi gộp các piece nhỏ lại cho đến khi vượt `chunk_size` thì flush. Nếu piece đơn lẻ vẫn quá lớn, đệ quy với separator tiếp theo. Base case: text đã nhỏ hơn `chunk_size` → trả về nguyên, hoặc hết separator → cắt cứng theo `chunk_size`.

### EmbeddingStore

**`add_documents` + `search`** — approach:

> Mỗi document được embed bằng `embedding_fn`, tạo record gồm `{id, content, embedding, metadata}` rồi append vào `self._store` (list in-memory). Nếu ChromaDB khả dụng, đồng thời add vào collection. Khi search, embed query rồi tính dot product với mọi stored embedding, sort descending và trả về top-k.

**`search_with_filter` + `delete_document`** — approach:

> `search_with_filter` **filter trước, search sau**: dùng list comprehension lọc records theo metadata_filter (tất cả key-value phải match), rồi mới chạy similarity search trên tập đã lọc. `delete_document` lọc bỏ tất cả record có `metadata["doc_id"] == doc_id`, trả về `True` nếu size giảm.

### KnowledgeBaseAgent

**`answer`** — approach:

> Gọi `store.search(question, top_k)` để lấy top-k chunks liên quan nhất. Nối content các chunk bằng `"\n\n"` thành context block. Xây dựng prompt theo format: `"Based on the following context, answer the question.\n\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer:"` rồi truyền vào `llm_fn` để sinh câu trả lời.

### Test Results

```
tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED
tests/test_solution.py::TestFixedSizeChunker::test_chunks_respect_size PASSED
tests/test_solution.py::TestFixedSizeChunker::test_correct_number_of_chunks_no_overlap PASSED
tests/test_solution.py::TestFixedSizeChunker::test_empty_text_returns_empty_list PASSED
tests/test_solution.py::TestFixedSizeChunker::test_no_overlap_no_shared_content PASSED
tests/test_solution.py::TestFixedSizeChunker::test_overlap_creates_shared_content PASSED
tests/test_solution.py::TestFixedSizeChunker::test_returns_list PASSED
tests/test_solution.py::TestFixedSizeChunker::test_single_chunk_if_text_shorter PASSED
tests/test_solution.py::TestSentenceChunker::test_chunks_are_strings PASSED
tests/test_solution.py::TestSentenceChunker::test_respects_max_sentences PASSED
tests/test_solution.py::TestSentenceChunker::test_returns_list PASSED
tests/test_solution.py::TestSentenceChunker::test_single_sentence_max_gives_many_chunks PASSED
tests/test_solution.py::TestRecursiveChunker::test_chunks_within_size_when_possible PASSED
tests/test_solution.py::TestRecursiveChunker::test_empty_separators_falls_back_gracefully PASSED
tests/test_solution.py::TestRecursiveChunker::test_handles_double_newline_separator PASSED
tests/test_solution.py::TestRecursiveChunker::test_returns_list PASSED
tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size PASSED
tests/test_solution.py::TestEmbeddingStore::test_add_more_increases_further PASSED
tests/test_solution.py::TestEmbeddingStore::test_initial_size_is_zero PASSED
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_content_key PASSED
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_score_key PASSED
tests/test_solution.py::TestEmbeddingStore::test_search_results_sorted_by_score_descending PASSED
tests/test_solution.py::TestEmbeddingStore::test_search_returns_at_most_top_k PASSED
tests/test_solution.py::TestEmbeddingStore::test_search_returns_list PASSED
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_non_empty PASSED
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_returns_string PASSED
tests/test_solution.py::TestComputeSimilarity::test_identical_vectors_return_1 PASSED
tests/test_solution.py::TestComputeSimilarity::test_opposite_vectors_return_minus_1 PASSED
tests/test_solution.py::TestComputeSimilarity::test_orthogonal_vectors_return_0 PASSED
tests/test_solution.py::TestComputeSimilarity::test_zero_vector_returns_0 PASSED
tests/test_solution.py::TestCompareChunkingStrategies::test_counts_are_positive PASSED
tests/test_solution.py::TestCompareChunkingStrategies::test_each_strategy_has_count_and_avg_length PASSED
tests/test_solution.py::TestCompareChunkingStrategies::test_returns_three_strategies PASSED
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_filter_by_department PASSED
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_no_filter_returns_all_candidates PASSED
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_returns_at_most_top_k PASSED
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_reduces_collection_size PASSED
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_false_for_nonexistent_doc PASSED
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED

============================= 42 passed in 0.07s ==============================
```

**Số tests pass:** 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

Embedding model: `all-MiniLM-L6-v2` (384-dim). Ngưỡng: high ≥ 0.6, low < 0.6.

| Pair | Sentence A                             | Sentence B                                      | Dự đoán | Actual Score | Đúng?   |
| ---- | -------------------------------------- | ----------------------------------------------- | ------- | ------------ | ------- |
| 1    | Tội trộm cắp tài sản bị phạt tù        | Hình phạt cho hành vi lấy cắp đồ của người khác | high    | 0.6695       | Đúng    |
| 2    | Người dưới 16 tuổi phạm tội            | Trẻ vị thành niên vi phạm pháp luật hình sự     | high    | 0.3699       | **Sai** |
| 3    | Bộ luật hình sự Việt Nam 2015          | Công thức nấu phở bò Hà Nội                     | low     | 0.5403       | Đúng    |
| 4    | Tình tiết giảm nhẹ trách nhiệm hình sự | Tình tiết tăng nặng trách nhiệm hình sự         | low     | 0.8204       | **Sai** |
| 5    | Tội phạm đặc biệt nghiêm trọng         | Tội phạm ít nghiêm trọng                        | low     | 0.8393       | **Sai** |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**

> **Pair 4 và 5** bất ngờ nhất: "giảm nhẹ" vs "tăng nặng" và "đặc biệt nghiêm trọng" vs "ít nghiêm trọng" có nghĩa **đối lập** nhưng cosine similarity lại rất cao (0.82, 0.84). Điều này cho thấy embedding model encode **chủ đề** (topic similarity) chứ không phải **quan hệ ngữ nghĩa** (antonym/synonym) — hai câu cùng nói về "trách nhiệm hình sự" nên gần nhau trong embedding space, dù ý nghĩa ngược nhau. Ngược lại, Pair 2 ("dưới 16 tuổi" vs "vị thành niên") chỉ đạt 0.37 dù cùng nghĩa — cho thấy model tiếng Anh xử lý tiếng Việt kém khi từ vựng khác nhau nhiều.

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân của bạn trong package `src`. **5 queries phải trùng với các thành viên cùng nhóm.**

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| #   | Query                                                                               | Gold Answer                                                                                                                          |
| --- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | Người từ đủ 14 tuổi đến dưới 16 tuổi phải chịu trách nhiệm hình sự về tội gì?       | Chỉ chịu TNHS về tội rất nghiêm trọng, đặc biệt nghiêm trọng tại các điều 123, 134, 141... (Điều 12)                                 |
| 2   | Hình phạt cho tội trộm cắp tài sản có giá trị từ 500 triệu đồng trở lên là gì?      | Phạt tù từ 12 năm đến 20 năm (Điều 173 k.4)                                                                                          |
| 3   | Các tình tiết giảm nhẹ trách nhiệm hình sự được quy định như thế nào?               | 22 tình tiết giảm nhẹ: ngăn chặn tác hại, tự nguyện bồi thường, phạm tội lần đầu... (Điều 51)                                        |
| 4   | Người gây tai nạn giao thông rồi bỏ chạy bị xử phạt như thế nào?                    | Phạt tù 3-10 năm (k.2), hậu quả đặc biệt nghiêm trọng: 7-15 năm (k.3) (Điều 260)                                                     |
| 5   | Tội phạm được phân loại thành mấy loại? Mỗi loại có mức hình phạt tối đa bao nhiêu? | 4 loại: ít nghiêm trọng (≤3 năm), nghiêm trọng (≤7), rất nghiêm trọng (≤15), đặc biệt nghiêm trọng (≤20/chung thân/tử hình) (Điều 9) |

### Kết Quả Của Tôi

Strategy: **ParentChildChunker (Custom)** | Embedding: **all-MiniLM-L6-v2**

| #   | Query                                   | Top-1 Retrieved Chunk (tóm tắt)                     | Score | Relevant? | Agent Answer (tóm tắt)                                             |
| --- | --------------------------------------- | --------------------------------------------------- | ----- | --------- | ------------------------------------------------------------------ |
| 1   | Người từ đủ 14 tuổi đến dưới 16 tuổi... | Trọn vẹn Điều 14 (Chuẩn bị phạm tội), thiếu Điều 12 | 0.876 | No        | Bắt được keyword độ tuổi nhưng sai trọng tâm, cần Điều 12          |
| 2   | Hình phạt cho tội trộm cắp 500 triệu... | Trọn vẹn Điều 176 (Chiếm giữ trái phép)             | 0.794 | No        | Trả lời đúng nội dung Điều 176 nhưng không phải Tội Trộm Cắp (173) |
| 3   | Các tình tiết giảm nhẹ TNHS...          | Trọn vẹn toàn bộ Điều 51                            | 0.769 | Yes       | Tóm tắt đầy đủ, chính xác toàn bộ 22 tình tiết giảm nhẹ            |
| 4   | Tai nạn giao thông rồi bỏ chạy...       | Điều 105 (Giảm mức hình phạt đã tuyên)              | 0.703 | No        | Không liên quan — lỗi embedding model mù từ đồng nghĩa tiếng Việt  |
| 5   | Tội phạm phân loại thành mấy loại...    | Điều 105 và Điều 110 (Gián điệp)                    | 0.784 | No        | Không tìm thấy Điều 9, trả lời không đúng trọng tâm                |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 1 / 5

> **So sánh với SentenceChunker (baseline):** Baseline cũng chỉ đạt 1/5 relevant (Q3 — Partial). Tuy nhiên, ở Q3 ParentChildChunker trả về trọn vẹn Điều 51 (22 tình tiết đầy đủ), trong khi SentenceChunker chỉ trả về một phần (khoản 3, thiếu khoản 1). Điều này chứng minh **chunking structural giữ context tốt hơn**, nhưng bottleneck nằm ở embedding model tiếng Anh không bắt được từ đồng nghĩa tiếng Việt.

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**

> Hiện tại với phần dữ liệu pháp luật của nhóm có thể sử dụng RecursiveChunker với chunk size 200 như phần thực hiện của anh Khánh Nam cho kết quả rất tốt mà cũng tối ưu về bộ nhớ. Do phần dữ liệu thu thập về theo dạng markdown đã có cấu trúc phân cấp chính xác (vì là văn bản pháp luật phát hành). Tuy nhiên cần lưu ý về kích thước chunksize cũng sẽ ảnh hưởng đến chất lượng của retrive cho LLM xử lý, sau khi nhóm thử chạy thêm các size chunks khác nhau thì thấy 200 kí tự đang trả về cosine với gold answer tốt hơn hầu hết với

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**

> Sau khi xem demo của nhóm khác có sử dụng bộ IR metrics (Precision@k, Recall@k, MAP@5, MRR, NDCG) để đánh giá retrieval — chuyên nghiệp hơn cách chấm cosine đơn thuần của nhóm. Tuy nhiên, kết quả các chunking strategy của họ gần như tương đương nhau cho thấy: khi embedding model là hằng số, chunking chỉ tạo khác biệt biên (marginal). Bài học rút ra là cần **nâng cấp embedding model** (multilingual, fine-tuned) cũng mang lại cải thiện lớn hơn so với chỉ tối ưu chunking.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**

> Thay đổi quan trọng nhất: dùng multilingual embedding model (ví dụ `paraphrase-multilingual-MiniLM-L12-v2`) thay vì `all-MiniLM-L6-v2` thuần tiếng Anh. Kết quả benchmark cho thấy 4/5 queries thất bại vì model không bắt được từ đồng nghĩa tiếng Việt ("gây tai nạn, bỏ chạy" vs "vi phạm giao thông, không cứu giúp" ở Q4). ParentChildChunker đã giải quyết vấn đề chunk coherence, nhưng bottleneck thực sự nằm ở embedding — kỹ thuật chunking tốt không thể cứu vãn một embedding model yếu về ngôn ngữ. Ngoài ra, sẽ thử Hybrid Search kết hợp BM25 (keyword matching) + semantic search để vớt lại các query mà embedding miss.

---

## Tự Đánh Giá

| Tiêu chí                    | Loại    | Điểm tự đánh giá |
| --------------------------- | ------- | ---------------- |
| Warm-up                     | Cá nhân | 5 / 5            |
| Document selection          | Nhóm    | 10 / 10          |
| Chunking strategy           | Nhóm    | 12 / 15          |
| My approach                 | Cá nhân | 10 / 10          |
| Similarity predictions      | Cá nhân | 5 / 5            |
| Results                     | Cá nhân | 10 / 10          |
| Core implementation (tests) | Cá nhân | 30 / 30          |
| Demo                        | Nhóm    | 0 / 5            |
| **Tổng**                    |         | **82 / 90**      |
