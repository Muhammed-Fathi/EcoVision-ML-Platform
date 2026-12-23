"""Web service layer for the experimental neural-knowledge plant analysis (A6 CP04).

Importing this package never imports torch or any sibling model, knowledge or
attribution module; those are loaded lazily only when the feature is enabled
and first used.
"""
