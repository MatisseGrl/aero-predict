"""Formulaires d'entrée. Les champs calculés ou inconnus sont systématiquement refusés."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Ref = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, pattern=r"^[a-zA-Z0-9-]{2,32}$", to_upper=True
    ),
]
Key = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9-]{1,64}$")]
Price = Annotated[float, Field(ge=0.01, le=1e9)]
Money = Annotated[float, Field(ge=0, le=1e9)]
Note = Annotated[str, Field(max_length=1000)]
Title = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=100,
        pattern=r"^[^<>\x00-\x1f]+$",
    ),
]
Hour = Annotated[str, Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]


class Form(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_null(self):
        """Un champ optionnel peut être omis, pas effacé avec null."""
        for key in self.model_fields_set:
            if getattr(self, key) is None:
                raise ValueError("Champ obligatoire.")
        return self


class Demo(Form):
    account: Literal["skyway", "aerolease"]


class Login(Form):
    email: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            to_lower=True,
            max_length=254,
            pattern=r"^[^\s@<>]+@[^\s@<>]+\.[^\s@<>]+$",
        ),
    ]
    password: Annotated[str, Field(min_length=8, max_length=128)]


class Register(Login):
    company: Title
    name: Title


class Profile(Form):
    id: Annotated[str, Field(max_length=32)]
    altitude: float
    mach: float
    power: float


class Purchase(Form):
    model: Title
    ref: Ref | None = None
    sn: Ref | None = None


class Manual(Form):
    model: Title
    ref: Ref
    sn: Ref
    price: Price
    ds: Annotated[int, Field(ge=1, le=4)]
    n: Annotated[int, Field(ge=1, le=1000)]
    profile: Profile


class Edit(Form):
    ref: Ref | None = None
    price: Price | None = None
    profile: Profile | None = None


class Simulation(Form):
    count: Annotated[int, Field(ge=1, le=2)]
    profile: Profile | None = None


class Pair(Form):
    left: Key
    right: Key


class Registration(Form):
    registration: Ref


class Plane(Registration, Pair):
    type: Title


class Rotation(Registration):
    day: Annotated[int, Field(ge=1, le=31)]
    code: Annotated[str, Field(pattern="^[A-Z]{3}$")]
    num: Annotated[int, Field(ge=1, le=9998)]
    out: Hour
    land: Hour
    back: Hour
    end: Hour


class Settings(Form):
    price: Price | None = None
    budget: Money | None = None
    perLeg: Money | None = None
    compact: bool | None = None


class Check(Form):
    step: Annotated[int, Field(ge=0, le=4)] | None = None
    inspection: Literal["", "review", "confirm"] | None = None
    part: Literal["", "repair", "order"] | None = None
    log: Annotated[list[Note], Field(max_length=1000)] | None = None


class Operations(Form):
    ticket: Annotated[int, Field(ge=0, le=3)] | None = None
    note: Note | None = None
    review: Note | None = None
    ops: Check | None = None


class Intervention(Form):
    key: Key
    title: Title
    date: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
    cost: Money
    note: Note = ""


class UpdateIntervention(Form):
    status: Literal["pending", "approved", "closed"] | None = None
    cost: Money | None = None
    note: Note | None = None
