async function checkTransaction() {
    const transactionId = document.getElementById("transactionId").value.trim();

    if (!transactionId) {
        alert("Please enter a transaction ID");
        return;
    }

    const response = await fetch(
        `http://127.0.0.1:8000/transaction/${transactionId}`
    );

    const data = await response.json();

    console.log(data);

    // Update your HTML with the returned result
}