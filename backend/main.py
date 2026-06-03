from fastapi import FastAPI
from api.upload import router as upload_router
app = FastAPI()

@app.get("/")
def home():
    return {"message": "RAGLab Backend Running"}

app.include_router(upload_router)