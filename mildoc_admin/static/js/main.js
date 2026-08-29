// 通用工具函数 + JWT 鉴权（FastAPI 后端，无 cookie session）

const TOKEN_KEY = 'mildoc_token';

// ============ JWT 鉴权 ============
const MildocAuth = {
    getToken: function () { return localStorage.getItem(TOKEN_KEY); },
    setToken: function (t) { if (t) localStorage.setItem(TOKEN_KEY, t); },
    clearToken: function () { localStorage.removeItem(TOKEN_KEY); },

    _goLogin: function () {
        if (!window.location.pathname.startsWith('/login')) {
            window.location.href = '/login';
        }
    },

    // 内部页面守卫：无 token 或 /api/auth/me 失败 → 跳登录；成功 → 渲染顶栏
    guard: function () {
        const self = this;
        const token = this.getToken();
        if (!token) { this._goLogin(); return Promise.resolve(null); }
        return fetch('/api/auth/me', { headers: { 'Authorization': 'Bearer ' + token } })
            .then(function (r) {
                if (!r.ok) { self.clearToken(); self._goLogin(); return null; }
                return r.json();
            })
            .then(function (d) {
                if (!d || !d.success) { self.clearToken(); self._goLogin(); return null; }
                self.renderHeader(d);
                return d;
            })
            .catch(function () { self.clearToken(); self._goLogin(); return null; });
    },

    renderHeader: function (d) {
        const role = d.role;
        const uname = (d.customer && (d.customer.nickname || d.customer.username)) || d.username || '用户';
        let links = '';
        if (role === 'admin') {
            links = '<a href="/files" class="nav-link">文件浏览</a>' +
                    '<a href="/admin/customers" class="nav-link">客户管理</a>' +
                    '<a href="/chat" class="nav-link">智能问答</a>';
        } else if (role === 'customer') {
            links = '<a href="/chat" class="nav-link">对话</a>';
        }
        const el = document.getElementById('mildoc-header');
        if (el) {
            el.innerHTML = '<div class="header-content">' +
                '<h1 class="logo">' + (role === 'admin' ? 'MilDoc 管理后台' : 'MilDoc 智能客服') + '</h1>' +
                '<nav class="nav">' + links +
                '<div class="user-info">' + escapeHtml(uname) + '</div>' +
                '<a href="javascript:void(0)" class="nav-link logout" onclick="MildocAuth.logout()">退出</a>' +
                '</nav></div>';
        }
    },

    logout: function () {
        this.clearToken();
        fetch('/api/auth/logout', { method: 'POST' }).catch(function () {});
        window.location.href = '/login';
    },

    // 带 JWT 的 fetch；401 自动清 token 并跳登录
    authFetch: function (url, options) {
        options = options || {};
        const headers = Object.assign({}, options.headers || {});
        const token = this.getToken();
        if (token) headers['Authorization'] = 'Bearer ' + token;
        const merged = Object.assign({}, options, { headers: headers });
        return fetch(url, merged).then(function (resp) {
            if (resp.status === 401) { MildocAuth.clearToken(); MildocAuth._goLogin(); }
            return resp;
        });
    }
};

function escapeHtml(s) {
    const div = document.createElement('div');
    div.textContent = (s == null) ? '' : s;
    return div.innerHTML;
}

// ============ 通用工具函数 ============
const Utils = {
    // 格式化文件大小
    formatFileSize: function (bytes) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB', 'TB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    },

    // 显示加载状态
    showLoading: function (element) {
        element.innerHTML = '<div class="loading">加载中...</div>';
    },

    // 显示错误信息
    showError: function (element, message) {
        element.innerHTML = `<div class="error">错误: ${message}</div>`;
    },

    // 发送 AJAX 请求（自动携带 JWT）
    ajax: function (url, methodOrOptions = {}) {
        let options = {};

        // 如果第二个参数是字符串，视为 HTTP method
        if (typeof methodOrOptions === 'string') {
            options = { method: methodOrOptions };
        } else {
            options = methodOrOptions;
        }

        const token = localStorage.getItem(TOKEN_KEY);
        const headers = Object.assign({ 'Content-Type': 'application/json' }, options.headers || {});
        if (token) headers['Authorization'] = 'Bearer ' + token;

        return fetch(url, {
            method: 'GET',
            headers: headers,
            ...options
        }).then(response => {
            if (response.status === 401) { MildocAuth.clearToken(); MildocAuth._goLogin(); }
            if (!response.ok) {
                // 对于404错误，尝试解析JSON响应以获取更详细的错误信息
                if (response.status === 404) {
                    return response.json().then(data => {
                        throw new Error(data.error || `文件不存在 (${response.status})`);
                    }).catch(() => {
                        throw new Error(`文件不存在 (${response.status})`);
                    });
                }

                // 尝试解析错误响应
                return response.json().then(data => {
                    throw new Error(data.error || `HTTP ${response.status}: ${response.statusText}`);
                }).catch(() => {
                    throw new Error(`HTTP ${response.status}: ${response.statusText}`);
                });
            }
            return response.json();
        });
    }
};

// 初始化页面
document.addEventListener('DOMContentLoaded', function () {
    // 自动隐藏闪现消息（兼容旧模板，FastAPI 下一般不再使用）
    const flashMessages = document.querySelectorAll('.flash-message');
    flashMessages.forEach(function (message) {
        setTimeout(function () {
            message.style.opacity = '0';
            setTimeout(function () {
                message.remove();
            }, 300);
        }, 5000);
    });
});
