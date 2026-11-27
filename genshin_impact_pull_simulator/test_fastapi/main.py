from fastapi import Depends, FastAPI
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from database import get_db
from models import Job, User
from schemas import JobDb, UserJobsDb, UserDb

app = FastAPI()


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.get("/users", response_model=list[UserDb])
def get_users(db: Session = Depends(get_db)):
    return db.scalars(select(User).order_by(User.id)).all()


@app.get("/jobs", response_model=list[JobDb])
def get_jobs(db: Session = Depends(get_db)):
    return db.scalars(select(Job).order_by(Job.id)).all()


@app.get("/userjobs", response_model=list[UserJobsDb])
def get_user_jobs(db: Session = Depends(get_db)):
    stmt = select(User).options(selectinload(User.jobs)).order_by(User.id)
    return db.scalars(stmt).all()
