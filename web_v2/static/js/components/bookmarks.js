// @ts-check

/**
 * Handle bookmark deletion requests.
 * @param {HTMLButtonElement} button 
 */
function deleteBookmark(button) {
    const patientId = button.getAttribute('data-patient-id') || '';
    const sessionId = button.getAttribute('data-session-id') || '';
    const bookmarkType = (button.getAttribute('data-bookmark-type') || 'session').toLowerCase();
    const channel = button.getAttribute('data-channel') || '';
    const timeSecRaw = button.getAttribute('data-time-sec');
    
    if (!patientId || !sessionId) return;
    if (!window.confirm(`Are you sure you want to delete this ${bookmarkType} bookmark?`)) return;

    /** @type {Object} */
    const payload = {
        remove: true,
        bookmark_type: bookmarkType
    };

    if (bookmarkType === 'event') {
        payload.channel = channel;
        if (timeSecRaw != null && timeSecRaw !== '') {
            payload.time_sec = Number(timeSecRaw);
        }
    }

    button.disabled = true;

    // Direct URL to our API endpoint
    fetch(`/api/patient/${encodeURIComponent(patientId)}/session/${encodeURIComponent(sessionId)}/bookmark`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    })
    .then(res => {
        if (!res.ok) throw new Error('Delete failed');
        return res.json();
    })
    .then(data => {
        if (!data || data.ok !== true) throw new Error('Delete failed');
        
        // Find row to remove
        const tr = button.closest('tr');
        if (tr) {
            tr.remove();
        }
        
        // If table is empty, reload page to display empty state message
        const tbody = document.querySelector('table tbody');
        if (tbody && tbody.querySelectorAll('tr').length === 0) {
            window.location.reload();
        }
    })
    .catch(err => {
        console.error("Bookmark deletion error:", err);
        alert('Could not delete bookmark.');
        button.disabled = false;
    });
}

// Bind event listeners on load
document.addEventListener('DOMContentLoaded', () => {
    const deleteButtons = document.querySelectorAll('.btn-delete-bookmark');
    deleteButtons.forEach(button => {
        button.addEventListener('click', (e) => {
            if (e.target instanceof HTMLButtonElement) {
                deleteBookmark(e.target);
            }
        });
    });
});
