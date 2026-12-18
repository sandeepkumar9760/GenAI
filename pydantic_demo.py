from pydantic import BaseModel, ValidationError

class Student(BaseModel):
    name: str
    age: int
    grade: str
    Address : str ="India"

new_student = {'name':'sandeep kumar' , 'age':23,'grade':'A'}

student = Student(**new_student)

print(student)