from pydantic import BaseModel, ValidationError
from typing import Optional
class Student(BaseModel):
    name: str
    age: int
    grade: str
    Address : str ="India"
    caste : Optional[str]=None

new_student = {'name':'sandeep kumar' , 'age':23,'grade':'A'}

student = Student(**new_student)

print(student)