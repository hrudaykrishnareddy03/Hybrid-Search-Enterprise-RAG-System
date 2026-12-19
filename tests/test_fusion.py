from langchain_core.documents import Document

from retrieval.fusion import reciprocal_rank_fusion


def make_doc(chunk_id, text="x"):
    return Document(page_content=text, metadata={"_chunk_id": chunk_id})


def test_doc_in_both_lists_ranks_first():
    dense = [make_doc("a"), make_doc("b"), make_doc("c")]
    sparse = [make_doc("b"), make_doc("d")]
    fused = reciprocal_rank_fusion([dense, sparse])
    assert fused[0].metadata["_chunk_id"] == "b"


def test_no_duplicates_in_output():
    dense = [make_doc("a"), make_doc("b")]
    sparse = [make_doc("a"), make_doc("b")]
    fused = reciprocal_rank_fusion([dense, sparse])
    assert len(fused) == 2


def test_top_n_limits_results():
    dense = [make_doc(str(i)) for i in range(10)]
    assert len(reciprocal_rank_fusion([dense], top_n=3)) == 3


def test_score_formula():
    fused = reciprocal_rank_fusion([[make_doc("a")], [make_doc("a")]], k=60)
    assert abs(fused[0].metadata["rrf_score"] - 2 / 61) < 1e-9


def test_empty_input():
    assert reciprocal_rank_fusion([[], []]) == []