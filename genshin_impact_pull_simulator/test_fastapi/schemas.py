from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class JobDb(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    company: str | None
    job_title: str | None
    length_of_year: Decimal | None
    salary: Decimal | None
    user_id: int | None


class UserDb(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str | None
    email: str | None
    sex: str | None
    phone: str | None
    age: int | None


class UserJobsDb(UserDb):
    jobs: list[JobDb]
