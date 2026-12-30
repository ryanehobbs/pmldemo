from setuptools import setup, find_packages

description = "Python Machine Learning Demo"

setup(
    name="pmldemo",
    version="2.0.0",
    description='Python Machine Learning Demo',
    long_description=description,
    url="https://github.com/ryanehobbs/pmldemo",
    license="",
    author="Ryan Hobbs",
    author_email="rhobbs@gmail.com",
    packages=find_packages(),
    package_data={'pml': ['samples/*']},
    classifiers=[
        # Reference: http://pypi.python.org/pypi?%3Aaction=list_classifiers
        "Development Status :: 7 - Inactive",
        "Programming Language :: Python",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Operating System :: OS Independent",
        "Intended Audience :: Developers"],
    install_requires=[
        'numpy >= 1.11.3',
        'scipy >= 0.18.1',
        'pandas >= 0.19.2',
        'six'
    ],
    entry_points={
        'console_scripts':['pmldemo=pml.pmldemo:main']},
)