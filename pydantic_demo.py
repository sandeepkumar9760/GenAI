from pydantic import BaseModel, ValidationError , EmailStr , Field
from typing import Optional

class Student(BaseModel):
    name: str
    age: int
    grade: str
    Address : str ="India"
    caste : Optional[str]=None
    email : EmailStr 
    cgpa : float = Field(gt=5.0 ,lt=10.0 ,default=5.0)


new_student = {'name':'sandeep kumar' , 'age':23,'grade':'A', 'email': 'sandeep.kumar@gmail.com' , 'cgpa' : 9.50}

student = Student(**new_student)

print(student)