"""Protections that apply across the system, such as spotting instructions hidden in profiles."""

from hiresense.safety.prompt_injection import InjectionDetector

__all__ = ["InjectionDetector"]
