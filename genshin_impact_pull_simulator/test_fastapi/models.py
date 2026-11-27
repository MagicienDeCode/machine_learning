from decimal import Decimal

from sqlalchemy import CHAR, DECIMAL, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str | None] = mapped_column(String(50))
    email: Mapped[str | None] = mapped_column(String(100))
    sex: Mapped[str | None] = mapped_column(CHAR(1))
    phone: Mapped[str | None] = mapped_column(String(15))
    age: Mapped[int | None]

    jobs: Mapped[list["Job"]] = relationship(back_populates="user")


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(primary_key=True)
    company: Mapped[str | None] = mapped_column(String(50))
    job_title: Mapped[str | None] = mapped_column(String(50))
    length_of_year: Mapped[Decimal | None] = mapped_column(DECIMAL(3, 1))
    salary: Mapped[Decimal | None] = mapped_column(DECIMAL(10, 2))
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))

    user: Mapped["User | None"] = relationship(back_populates="jobs")
