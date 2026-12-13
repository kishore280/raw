from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_EMBEDDING_MODEL = "minishlab/potion-base-32M"  # small static model, runs on CPU

# A new type only where the data is different. Names carry the unit:
# *_chars count characters, *_tokens count tokens.
# Sliding window means just increase overlap


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FixedConfig(_Frozen):
    method: Literal["Fixed"] = "Fixed"
    max_chars: int = Field(gt=0)


class CharConfig(_Frozen):
    """The methods that count characters and can overlap."""

    method: Literal["Fixed-Overlap", "Sentence", "Paragraph", "Recursive"]
    max_chars: int = Field(gt=0)
    overlap_chars: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def overlap_smaller_than_size(self) -> Self:
        if self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must be smaller than max_chars")
        return self


class StructureConfig(_Frozen):
    """Cut at the headings (# lines) of the page. A section longer than max_chars is cut again (Recursive)."""

    method: Literal["Structure"] = "Structure"
    max_chars: int = Field(gt=0)


class HierarchicalConfig(_Frozen):
    """Big parent chunks, and small child chunks cut inside each parent. Index the children, read the parents."""

    method: Literal["Hierarchical"] = "Hierarchical"
    parent_max_chars: int = Field(gt=0)
    child_max_chars: int = Field(gt=0)
    child_overlap_chars: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def children_fit_in_the_parent(self) -> Self:
        if self.child_max_chars >= self.parent_max_chars:
            raise ValueError("child_max_chars must be smaller than parent_max_chars")
        if self.child_overlap_chars >= self.child_max_chars:
            raise ValueError("child_overlap_chars must be smaller than child_max_chars")
        return self


class TokenBasedConfig(_Frozen):
    method: Literal["Token-Based"] = "Token-Based"
    max_tokens: int = Field(gt=0)
    overlap_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def overlap_smaller_than_size(self) -> Self:
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens must be smaller than max_tokens")
        return self


class SemanticConfig(_Frozen):
    method: Literal["Semantic"] = "Semantic"
    max_tokens: int = Field(gt=0)
    similarity_threshold: float = Field(default=0.5, gt=0, lt=1)
    min_sentences: int = Field(default=3, ge=1)  # fewer gave many tiny chunks in our test
    embedding_model: str = DEFAULT_EMBEDDING_MODEL


class PropositionConfig(_Frozen):
    """A model on OpenRouter rewrites each passage as short, self-contained facts. The key is in OPENROUTER_API_KEY."""

    method: Literal["Proposition"] = "Proposition"
    passage_max_chars: int = Field(default=1500, gt=0)  # one model call per passage
    model: str = "anthropic/claude-haiku-5.5"


ChunkConfig = FixedConfig | CharConfig | StructureConfig | HierarchicalConfig | TokenBasedConfig | SemanticConfig | PropositionConfig
