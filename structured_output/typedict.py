from typing import TypedDict 

class Person(TypedDict):
    name: str
    age: int
    email: str

temp :Person = {
    "name": "John Doe",
    "age": 30,
    "email": "john.doe@example.com"
}
print(temp )