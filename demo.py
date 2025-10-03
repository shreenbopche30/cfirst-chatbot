from fastapi import FastAPI
app= FastAPI()

@app.get("/hello")
def greet():
    return{"message":"Hello,swagger!"}