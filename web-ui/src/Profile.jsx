import { useEffect, useState } from 'react'
import './ProfileSettings.css'

const initialAuth = {
    google_configured: false,
    apple_configured: false,
    login_ready: false,
}

export default function Profile() {
    const [name, setName] = useState('')
    const [username, setUsername] = useState('')
    const [dob, setDob] = useState('')
    const [notice, setNotice] = useState('')
    const [auth, setAuth] = useState(initialAuth)
    const [user, setUser] = useState(null)
    const [checking, setChecking] = useState(true)
    const [busy, setBusy] = useState(false)

    useEffect(() => {
        let active = true

        Promise.all([
            fetch('/api/auth/status'),
            fetch('/api/auth/me'),
        ])
            .then(async ([statusResponse, userResponse]) => {
                if (!statusResponse.ok || !userResponse.ok) {
                    throw new Error('Authentication service is unavailable.')
                }
                const status = await statusResponse.json()
                const session = await userResponse.json()
                if (!active) return
                setAuth(status)
                setUser(session.authenticated ? session.user : null)
                if (session.authenticated && session.user) {
                    setName(session.user.name || '')
                    setUsername(session.user.username || '')
                    setDob(session.user.date_of_birth || '')
                }
            })
            .catch(() => {
                if (active) {
                    setNotice('Cannot reach the authentication backend. Start the API and try again.')
                }
            })
            .finally(() => {
                if (active) setChecking(false)
            })

        return () => {
            active = false
        }
    }, [])

    function startLogin(provider) {
        const configured = provider === 'google'
            ? auth.google_configured
            : auth.apple_configured

        if (!configured) {
            setNotice(
                `${provider === 'google' ? 'Google' : 'Apple'} sign-in is not configured yet. Provider credentials can be added later.`
            )
            return
        }

        window.location.assign(`/api/auth/${provider}/login`)
    }

    async function signOut() {
        if (!user) {
            setNotice('You are already signed out.')
            return
        }

        setBusy(true)
        try {
            const response = await fetch('/api/auth/logout', {
                method: 'POST',
            })
            if (!response.ok) throw new Error('Sign-out failed.')

            setUser(null)

            window.dispatchEvent(new Event('personal-ai-auth-changed'))
            setNotice('You have been signed out.')
        } catch {
            setNotice('Could not sign out. Check the backend and try again.')
        } finally {
            setBusy(false)
        }
    }

    async function saveProfile() {
        if (!user) {
            setNotice('Please sign in with Google before saving your profile.')
            return
        }

        setBusy(true)
        setNotice('')

        try {
            const response = await fetch('/api/auth/profile', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    name: name.trim() || user.name || '',
                    username: username.trim(),
                    date_of_birth: dob || null,
                }),
            })

            const result = await response.json()

            if (!response.ok) {
                throw new Error(result.detail || 'Could not save profile.')
            }

            setUser(result.user)
            setName(result.user.name || '')
            setUsername(result.user.username || '')
            setDob(result.user.date_of_birth || '')
            setNotice('Profile saved successfully to your StarV account.')
        } catch (error) {
            setNotice(error.message || 'Could not save profile. Please try again.')
        } finally {
            setBusy(false)
        }
    }

    return (
        <section className="settings-page">
            <header className="settings-header">
                <div>
                    <h1>Profile</h1>
                    <p>Manage your StarV account and personal details.</p>
                </div>
            </header>

            {notice && <p className="settings-notice" role="status">{notice}</p>}

            <div className="settings-content profile-page-content">
                <div className="profile-avatar">
                    {user?.name?.slice(0, 1)?.toUpperCase() || 'P'}
                </div>

                <h2>Personal details</h2>

                {user && (
                    <div className="settings-notice" role="status">
                        <strong>Connected with {user.provider === 'google' ? 'Google' : 'Apple'}</strong>
                        {user.email && <p>{user.email}</p>}
                        {user.name && <p>{user.name}</p>}
                    </div>
                )}

                <label>
                    Name
                    <input
                        value={name}
                        onChange={(event) => setName(event.target.value)}
                        placeholder={user?.name || 'Your name'}
                    />
                </label>

                <label>
                    Username
                    <input
                        value={username}
                        onChange={(event) => setUsername(event.target.value)}
                        placeholder="@username"
                    />
                </label>

                <label>
                    Date of birth
                    <input
                        type="date"
                        value={dob}
                        onChange={(event) => setDob(event.target.value)}
                    />
                </label>

                <button
                    type="button"
                    className="primary-action"
                    onClick={saveProfile}
                    disabled={busy || !user}
                >
                    {busy ? 'Saving...' : 'Save profile'}
                </button>

                <h2>Account connection</h2>
                <p>
                    {checking
                        ? 'Checking authentication status...'
                        : auth.login_ready
                            ? 'Choose a configured provider to sign in.'
                            : 'Sign-in buttons are ready. Provider credentials can be configured later.'}
                </p>

                <div className="settings-actions">
                    <button
                        type="button"
                        onClick={() => { console.log('GOOGLE_BUTTON_CLICKED'); startLogin('google'); }}
                        disabled={busy}
                    >
                        <img className="auth-provider-icon" src="/google.png" alt="" />
                        <span>Continue with Google</span>
                    </button>

                    <button
                        type="button"
                        onClick={() => { console.log('APPLE_BUTTON_CLICKED'); startLogin('apple'); }}
                        disabled={busy}
                    >
                        <img className="auth-provider-icon" src="/apple.png" alt="" />
                        <span>Continue with Apple</span>
                    </button>
                </div>

                <div className="settings-row">
                    <div>
                        <strong>Sign out</strong>
                        <p>
                            {user
                                ? 'End your authenticated session.'
                                : 'No external account is connected.'}
                        </p>
                    </div>
                    <button
                        type="button"
                        onClick={() => { console.log('SIGNOUT_BUTTON_CLICKED'); signOut(); }}
                        disabled={busy}
                    >
                        {busy ? 'Signing out...' : 'Sign out'}
                    </button>
                </div>

                <p className="profile-security-note">
                    {user
                        ? 'An authenticated provider session is active in this browser.'
                        : 'Authentication status is checked with the backend. A successful login requires valid provider credentials and callback configuration.'}
                </p>
            </div>
        </section>
    )
}






