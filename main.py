from fastapi import FastAPI, Query
import fakenews, deapvoice, deapFakeLive

app = FastAPI()

path = './'

@app.get('analysis')
def read_data(
    request: str = Query(..., description = 'url 정보')
    

) :
    json_data()

