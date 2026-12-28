from dataclasses import dataclass, field


@dataclass
class Reference:
    content_id: str | None
    text: str
    doi: list[str]
    pub: list[str]


@dataclass
class Table:
    table_id: str
    title: str = ""
    footer: str = ""
    data_path: str | None = None
    image_path: str | None = None


@dataclass
class Figure:
    figure_id: str
    caption: str = ""
    image_path: str | None = None


@dataclass
class Article:
    url: str
    unique_code: str
    title: str = ""
    body_path: str | None = None
    tables: list[Table] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)
    references: list[Reference] = field(default_factory=list)
