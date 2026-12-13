from pydantic import BaseModel, ConfigDict, Field


class Page(BaseModel):
    model_config = ConfigDict(frozen=True)

    number: int = Field(ge=1)
    text: str
    section: str | None = None


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)  # unique inside one run, for example "p7-3" (page 7, fourth chunk)
    parent_id: str | None = None  # the bigger chunk this one sits inside, or was made from
    text: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    section: str | None = None
    # offset of `text` inside the page text; None when the splitter rewrote the text
    start_index: int | None = Field(default=None, ge=0)
