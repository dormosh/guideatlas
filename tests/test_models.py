from guideatlas.scraper.models import Article, Figure, Reference, Table


class TestModels:
    def test_article_defaults(self) -> None:
        a = Article(url="https://example.com", unique_code="abc123")
        assert a.title == ""
        assert a.tables == []
        assert a.figures == []
        assert a.references == []

    def test_table_defaults(self) -> None:
        t = Table(table_id="T1")
        assert t.title == ""
        assert t.footer == ""
        assert t.data_path is None
        assert t.image_path is None

    def test_figure_defaults(self) -> None:
        f = Figure(figure_id="f1")
        assert f.caption == ""
        assert f.image_path is None

    def test_reference_fields(self) -> None:
        r = Reference(content_id="ref1", text="Some text", doi=["d1"], pub=["p1"])
        assert r.content_id == "ref1"
        assert r.text == "Some text"
