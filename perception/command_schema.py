"""The JSON shape the LLM must answer with (also used to validate its reply)."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

Select = Literal["any", "leftmost", "rightmost", "frontmost", "backmost",
                 "closest_to_robot", "farthest_from_robot", "nth_from_left", "nth_from_right", "all"]


class PickTarget(BaseModel):
    id: Optional[str] = Field(None, description="block id the user named, e.g. 'B3', or 'it' for the last block moved")
    color: Optional[str] = Field(None, description="colour word the user used, e.g. 'red'")
    select: Select = Field("any", description="which one among the matches")
    nth: Optional[int] = Field(None, description="1-based number for nth_from_left / nth_from_right")
    on: Optional[str] = Field(None, description="only blocks on this plate/block id, e.g. 'P2', or 'table'")


class PlaceTarget(BaseModel):
    kind: Literal["plate", "block"] = Field("plate", description="put it on a plate, or stack it on a block")
    id: Optional[str] = Field(None, description="plate or block id the user named, e.g. 'P3' for 'plate 3'")
    color: Optional[str] = None
    select: Select = "any"
    nth: Optional[int] = Field(None, description="1-based, e.g. 3 for 'the third plate' with select nth_from_left")


class Step(BaseModel):
    action: Literal["pick_place", "home", "list", "none"]
    pick: Optional[PickTarget] = None
    place: Optional[PlaceTarget] = None


class Command(BaseModel):
    steps: List[Step] = Field(default_factory=list)
    clarify: Optional[str] = Field(None, description="a question for the user if the request is unclear")
