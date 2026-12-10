from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import pickle
import numpy as np

app = FastAPI()
templates = Jinja2Templates(directory="templates")

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

target_names = ['setosa', 'versicolor', 'virginica']


# Главная страница
@app.get("/", response_class=HTMLResponse)
async def read_item(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


# Твоя старая функция для цветка (ничего не меняем)
@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request,
                  sepal_length: float = Form(...),
                  sepal_width: float = Form(...),
                  petal_length: float = Form(...),
                  petal_width: float = Form(...)):
    data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(data)[0]
    result_name = target_names[prediction]

    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "result": result_name,
            "sl": sepal_length, "sw": sepal_width,
            "pl": petal_length, "pw": petal_width
        }
    )


# НОВАЯ функция для ФИО
@app.post("/student", response_class=HTMLResponse)
async def show_student(request: Request,
                       surname: str = Form(...),
                       name: str = Form(...),
                       group: str = Form(...)):
    return templates.TemplateResponse(
        request=request,
        name="student.html",
        context={
            "surname": surname,
            "name": name,
            "group": group
        }
    )