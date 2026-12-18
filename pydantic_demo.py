from pydantic import BaseModel, ValidationError , EmailStr
from typing import Optional
class Student(BaseModel):
    name: str
    age: int
    grade: str
    Address : str ="India"
    caste : Optional[str]=None
    email : EmailStr 
new_student = {'name':'sandeep kumar' , 'age':23,'grade':'A', 'email': 'sandeep.kumar@gmail.com' }

student = Student(**new_student)

print(student)