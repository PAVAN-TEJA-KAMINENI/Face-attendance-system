import winsound


def success_sound():
    """Play sound when attendance is marked."""
    winsound.MessageBeep(winsound.MB_ICONASTERISK)


def already_marked_sound():
    """Play sound when attendance is already marked."""
    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)


def unknown_sound():
    """Play sound for unknown person."""
    winsound.MessageBeep(winsound.MB_ICONHAND)


def registration_complete_sound():
    """Play sound after registration."""
    winsound.MessageBeep(winsound.MB_OK)