from setuptools import setup,find_packages
from typing import List

CONST_E = "-e ."

def get_requirements(filePath:str)->List[str]:

    requirements=[]
    with open(filePath) as file_obj:
        requirements = file_obj.readlines()
        requirements = [req.replace("\n", "") for req in requirements]

        if CONST_E in requirements:
            requirements.remove(CONST_E)

    return requirements
setup(
name='ML_Project',
version='0.0.1',
author='Chandan Kumar Sahoo',
author_email='sahoochandankumar96@gmail.com',
packages=find_packages(),
install_requires=get_requirements('requirements.txt')
)