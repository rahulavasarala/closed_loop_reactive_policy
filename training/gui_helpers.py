"""Small shared Tk helpers for inference and PPO control panels."""


def build_fields(frame, labels, *, row_offset=0):
    from tkinter import ttk
    fields = {}
    for row, (key, label) in enumerate(labels, start=row_offset):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky='w', padx=(0, 16), pady=3)
        fields[key] = ttk.Label(frame, text='--')
        fields[key].grid(row=row, column=1, sticky='w', pady=3)
    return fields
