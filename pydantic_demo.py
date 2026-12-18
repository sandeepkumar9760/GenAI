from pydantic import BaseModel, ValidationError

class Student(BaseModel):
    name: str
    age: int
    grade: str

new_student = {'name':'sandeep kumar' , 'age':22,'grade':'A'}

student = Student(**new_student)

print(student)