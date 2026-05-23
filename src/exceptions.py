"""
Custom exception for the image-segmentation-unet project.
Whenever raised, the error message includes the file and line number where it was instantiated,
making debugging straightforward.
"""

import inspect

# src/exceptions.py
"""
Custom exception for the image-segmentation-unet project.
Whenever raised, the error message includes the file and line number where it was instantiated,
making debugging straightforward.
"""

import inspect


class ProjectException(Exception):
    """
    Base exception that appends file and line information to any error message.
    Use this throughout the project to get precise error locations.
    """
    def __init__(self, message: str):
        # Get the caller frame (the place where the exception is actually raised)
        frame = inspect.currentframe().f_back
        filename = frame.f_code.co_filename
        lineno = frame.f_lineno
        full_message = f"[{filename}:{lineno}] {message}"
        super().__init__(full_message)


class DataIngestionError(ProjectException):
   """specifically for data ingestion exceptions"""
   pass
