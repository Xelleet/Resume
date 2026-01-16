from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np
from typing import List, Dict
from model import model
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(
    title = 'API для оценки качества резюме',
    description='Нейросеть для определения качества резюме по 5 параметрам',
    version='1.0.0'
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ResumeRequest(BaseModel):
    length: float = Field(..., description='Длина резюме в словах', ge=0)
    action_verbs: float = Field(..., description='Процент глаголов действия', ge=0, le=100)
    has_metrics: float = Field(..., description='Есть ли метрики (1-да, 0-нет)', ge=0, le=1)
    errors_per_100: float = Field(..., description="Ошибок на 100 слов", ge=0)
    structured: float = Field(..., description='Структурированность (1-да, 0-нет)', ge=0, le=1)

    class Config:
        json_schema_extra = {
            "example": {
                "length": 280,
                "action_verbs": 20,
                "has_metrics": 1,
                "errors_per_100": 1.2,
                'structured': 1
            }
        }

class BatchResumeRequest(BaseModel):
    resumes: List[ResumeRequest]

class PredictionResponse(BaseModel):
    probability: float
    quality: str
    is_good: bool
    features: List[float]

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]

@app.get("/")  # Декоратор для обработки GET запросов по пути "/"
async def root():  # Асинхронная функция-обработчик
    """Корневой эндпоинт (возвращает информацию о доступных эндпоинтах)"""
    return {
        "message": "Добро пожаловать в API оценки качества резюме!",  # Приветственное сообщение
        "endpoints": {  # Список доступных эндпоинтов
            "GET /": "Этот экран",  # Текущая страница
            "POST /predict/": "Оценить одно резюме",  # Эндпоинт для одного резюме
            "POST /predict/batch/": "Оценить несколько резюме",  # Эндпоинт для нескольких резюме
            "GET /health/": "Проверка работы API"  # Эндпоинт проверки здоровья
        }
    }

@app.get('/health/')
async def health_check():
    return {
        "status": 'healthy',
        'model_loaded': True,
        'message': "API работает корректно"
    }

@app.post('/predict/', response_model=PredictionResponse)
async def predict_single(resume: ResumeRequest):
    try:
        features = [
            resume.length,
            resume.action_verbs,
            resume.has_metrics,
            resume.errors_per_100,
            resume.structured
        ]
        result = model.predict(features)
        result['features'] = features
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при предсказании: {str(e)}")

@app.post('/predict/batch/', response_model=BatchPredictionResponse)
async def predict_batch(batch_request: BatchResumeRequest):
    try:
        predictions = []
        for resume in batch_request.resumes:
            features = [
                resume.length,
                resume.action_verbs,
                resume.has_metrics,
                resume.errors_per_100,
                resume.structured
            ]
            result = model.predict(features)
            result['features'] = features
            predictions.append(result)
            return {'predictions': predictions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при предсказании пакетов: {str(e)}")

@app.get("/examples/")  # GET запрос для получения примеров
async def get_examples():  # Функция возвращает примеры резюме
    """Примеры резюме для тестирования (полезно для разработки и демонстрации)"""
    return {
        "good_example": {  # Пример хорошего резюме
            "length": 280,  # Идеальная длина
            "action_verbs": 20,  # Хороший процент глаголов
            "has_metrics": 1,  # Есть метрики
            "errors_per_100": 1.2,  # Мало ошибок
            "structured": 1  # Структурированное
        },
        "bad_example": {  # Пример плохого резюме
            "length": 120,  # Слишком короткое
            "action_verbs": 5,  # Мало глаголов
            "has_metrics": 0,  # Нет метрик
            "errors_per_100": 6.5,  # Много ошибок
            "structured": 0  # Неструктурированное
        },
        "borderline_example": {  # Пример пограничного случая
            "length": 450,  # Длинное, но остальные параметры хорошие
            "action_verbs": 25,
            "has_metrics": 1,
            "errors_per_100": 0.8,
            "structured": 1
        }
    }