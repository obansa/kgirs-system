from sqlalchemy import Column, Integer, String, DateTime
from datetime import datetime
from db import Base, engine

class TruckRecord(Base):
    __tablename__ = "truck_records"

    id = Column(Integer, primary_key=True, index=True)
    license_plate = Column(String, nullable=True)
    time = Column(String, nullable=False)
    date = Column(String, nullable=False)
    image_url = Column(String, nullable=False)
    status = Column(String, default="pending")

# We don't want to recreate tables if they already exist from the dashboard init
# Base.metadata.create_all(bind=engine)
