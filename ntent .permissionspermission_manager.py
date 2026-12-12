[1mdiff --git a/permissions/permission_manager.py b/permissions/permission_manager.py[m
[1mnew file mode 100644[m
[1mindex 0000000..84e7895[m
[1m--- /dev/null[m
[1m+++ b/permissions/permission_manager.py[m
[36m@@ -0,0 +1,111 @@[m
[32m+[m[32mimport json[m
[32m+[m[32mfrom pathlib import Path[m
[32m+[m
[32m+[m
[32m+[m[32mclass PermissionManager:[m
[32m+[m
[32m+[m[32m    def __init__(self):[m
[32m+[m[32m        self.permission_file = ([m
[32m+[m[32m            Path(__file__).parent / "permissions.json"[m
[32m+[m[32m        )[m
[32m+[m
[32m+[m[32m        self.permissions = self._load_permissions()[m
[32m+[m
[32m+[m[32m    # -------------------------[m
[32m+[m[32m    # LOAD PERMISSIONS[m
[32m+[m[32m    # -------------------------[m
[32m+[m
[32m+[m[32m    def _load_permissions(self):[m
[32m+[m
[32m+[m[32m        if not self.permission_file.exists():[m
[32m+[m[32m            return {}[m
[32m+[m
[32m+[m[32m        with open([m
[32m+[m[32m            self.permission_file,[m
[32m+[m[32m            "r",[m
[32m+[m[32m            encoding="utf-8"[m
[32m+[m[32m        ) as file:[m
[32m+[m
[32m+[m[32m            return json.load(file)[m
[32m+[m
[32m+[m[32m    # -------------------------[m
[32m+[m[32m    # SAVE PERMISSIONS[m
[32m+[m[32m    # -------------------------[m
[32m+[m
[32m+[m[32m    def _save_permissions(self):[m
[32m+[m
[32m+[m[32m        with open([m
[32m+[m[32m            self.permission_file,[m
[32m+[m[32m            "w",[m
[32m+[m[32m            encoding="utf-8"[m
[32m+[m[32m        ) as file:[m
[32m+[m
[32m+[m[32m            json.dump([m
[32m+[m[32m                self.permissions,[m
[32m+[m[32m                file,[m
[32m+[m[32m                indent=4[m
[32m+[m[32m            )[m
[32m+[m
[32m+[m[32m    # -------------------------[m
[32m+[m[32m    # ALLOW[m
[32m+[m[32m    # -------------------------[m
[32m+[m
[32m+[m[32m    def allow(self, resource):[m
[32m+[m
[32m+[m[32m        self.permissions[resource] = True[m
[32m+[m
[32m+[m[32m        self._save_permissions()[m
[32m+[m
[32m+[m[32m    # -------------------------[m
[32m+[m[32m    # DENY[m
[32m+[m[32m    # -------------------------[m
[32m+[m
[32m+[m[32m    def deny(self, resource):[m
[32m+[m
[32m+[m[32m        self.permissions[resource] = False[m
[32m+[m
[32m+[m[32m        self._save_permissions()[m
[32m+[m
[32m+[m[32m    # -------------------------[m
[32m+[m[32m    # CHECK PERMISSION[m
[32m+[m[32m    # -------------------------[m
[32m+[m
[32m+[m[32m    def is_allowed(self, resource):[m
[32m+[m
[32m+[m[32m        resource = resource.lower().strip()[m
[32m+[m
[32m+[m[32m        for permission, allowed in self.permissions.items():[m
[32m+[m
[32m+[m[32m            if permission.lower().strip() == resource:[m
[32m+[m[32m                return allowed[m
[32m+[m
[32m+[m[32m        return False[m
[32m+[m
[32m+[m[32m    # -------------------------[m
[32m+[m[32m    # GET ALL PERMISSIONS[m
[32m+[m[32m    # -------------------------[m
[32m+[m
[32m+[m[32m    def get_permissions(self):[m
[32m+[m
[32m+[m[32m        return self.permissions[m
[32m+[m
[32m+[m
[32m+[m[32m# =================================[m
[32m+[m[32m# TEST[m
[32m+[m[32m# =================================[m
[32m+[m
[32m+[m[32mif __name__ == "__main__":[m
[32m+[m
[32m+[m[32m    permission = PermissionManager()[m
[32m+[m
[32m+[m[32m    permission.allow("VS Code")[m
[32m+[m
[32m+[m[32m    print([m
[32m+[m[32m        "VS Code allowed:",[m
[32m+[m[32m        permission.is_allowed("VS Code")[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m[32m    print([m
[32m+[m[32m        "Chrome allowed:",[m
[32m+[m[32m        permission.is_allowed("Chrome")[m
[32m+[m[32m    )[m
\ No newline at end of file[m
