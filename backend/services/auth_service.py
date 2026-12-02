from typing import Optional
from sqlalchemy.orm import Session
from backend.app import models
from backend.app.auth import auth as auth_utils


def register_user(db: Session, username: str, password: str) -> models.User:
    clean_username = username.strip()
    if not clean_username or not password:
        raise ValueError("Username and password are required.")
    existing = db.query(models.User).filter(models.User.username == clean_username).first()
    if existing:
        raise ValueError("Username already registered.")
    hashed_password = auth_utils.get_password_hash(password)
    new_user = models.User(username=clean_username, hashed_password=hashed_password)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user


def authenticate_user(db: Session, username: str, password: str) -> Optional[models.User]:
    user = db.query(models.User).filter(models.User.username == username.strip()).first()
    if not user or not auth_utils.verify_password(password, user.hashed_password):
        return None
    return user


def issue_token_for_user(user: models.User) -> str:
    return auth_utils.create_access_token(data={"sub": user.username})


def get_user_from_token(db: Session, token: str) -> Optional[models.User]:
    from jose import JWTError, jwt
    from backend.app.config import JWT_SECRET

    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[auth_utils.ALGORITHM])
        username = payload.get("sub")
        if not username:
            return None
    except JWTError:
        return None
    return db.query(models.User).filter(models.User.username == username).first()


def get_or_create_guest_user(db: Session, username: str = "demo_engineer") -> models.User:
    """Return an existing default/demo user or create one for frictionless Streamlit usage."""
    user = db.query(models.User).filter(models.User.username == username).first()
    if user:
        return user
    hashed = auth_utils.get_password_hash("subbot-demo-user")
    user = models.User(username=username, hashed_password=hashed)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user
