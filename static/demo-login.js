'use strict';
const fillButton = document.getElementById('fill-demo');
fillButton.addEventListener('click', () => {
  const password = document.getElementById('password');
  document.getElementById('username').value = 'admin';
  password.value = document.getElementById('demo-password').textContent;
  password.dispatchEvent(new Event('input', { bubbles: true }));
  password.form.querySelector('button[type="submit"]').focus();
});
