import subprocess
import time
import pyautogui


class ComputerControl:

    def open_application(self, command):
        try:
            subprocess.Popen(command)

            return {
                "status": "success",
                "message": f"Application opened: {command}"
            }

        except Exception as error:
            return {
                "status": "error",
                "message": str(error)
            }

    def wait(self, seconds=2):
        time.sleep(seconds)

    def move_mouse(self, x, y):
        pyautogui.moveTo(x, y, duration=0.3)

    def click(self, x=None, y=None):
        if x is not None and y is not None:
            pyautogui.click(x, y)
        else:
            pyautogui.click()

    def type_text(self, text, interval=0.03):
        pyautogui.write(text, interval=interval)

    def press_key(self, key):
        pyautogui.press(key)


if __name__ == "__main__":

    computer = ComputerControl()

    print("Computer Control: READY")